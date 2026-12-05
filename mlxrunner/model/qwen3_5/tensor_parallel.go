package qwen3_5

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

var _ model.TensorParallelModel = (*Model)(nil)

func (cfg *Config) LocalAttentionHeads() int32 {
	if cfg.TP == nil {
		return cfg.NumAttentionHeads
	}
	return cfg.NumAttentionHeads / int32(cfg.TP.World)
}

func (cfg *Config) LocalKeyValueHeads() int32 {
	if cfg.TP == nil {
		return cfg.NumKeyValueHeads
	}
	return cfg.NumKeyValueHeads / int32(cfg.TP.World)
}

func (cfg *Config) LocalLinearKeyHeads() int32 {
	if cfg.TP == nil {
		return cfg.LinearNumKeyHeads
	}
	return cfg.LinearNumKeyHeads / int32(cfg.TP.World)
}

func (cfg *Config) LocalLinearValueHeads() int32 {
	if cfg.TP == nil {
		return cfg.LinearNumValueHeads
	}
	return cfg.LinearNumValueHeads / int32(cfg.TP.World)
}

// SetTensorParallel installs the runner's collective group before weight
// loading. Dense Qwen3.5 uses the same column/row parallel projection scheme as
// Flint, plus head-aware sharding for the recurrent GatedDeltaNet branch.
func (m *Model) SetTensorParallel(tp *nn.TensorParallel) error {
	if tp == nil {
		m.TP = nil
		return nil
	}
	if tp.World < 2 {
		return fmt.Errorf("Qwen3.5 tensor parallel world size must be at least 2")
	}
	if m.NumExperts > 0 {
		return fmt.Errorf("Qwen3.5 MoE tensor parallel is not implemented")
	}

	world := int32(tp.World)
	keyDim := m.LinearNumKeyHeads * m.LinearKeyHeadDim
	valueDim := m.LinearNumValueHeads * m.LinearValueHeadDim
	for name, value := range map[string]int32{
		"attention heads":        m.NumAttentionHeads,
		"KV heads":               m.NumKeyValueHeads,
		"linear key heads":       m.LinearNumKeyHeads,
		"linear value heads":     m.LinearNumValueHeads,
		"dense MLP":              m.IntermediateSize,
		"attention output":       m.NumAttentionHeads * m.HeadDim,
		"packed attention gate":  m.NumAttentionHeads * m.HeadDim * 2,
		"linear key dimension":   keyDim,
		"linear value dimension": valueDim,
	} {
		if value%world != 0 {
			return fmt.Errorf("Qwen3.5 %s (%d) are not divisible by TP world size %d", name, value, world)
		}
	}
	if m.QuantGroupSize > 0 {
		group := world * int32(m.QuantGroupSize)
		for name, value := range map[string]int32{
			"hidden size":            m.HiddenSize,
			"dense MLP":              m.IntermediateSize,
			"attention output":       m.NumAttentionHeads * m.HeadDim,
			"packed attention gate":  m.NumAttentionHeads * m.HeadDim * 2,
			"linear key dimension":   keyDim,
			"linear value dimension": valueDim,
		} {
			if value%group != 0 {
				return fmt.Errorf("Qwen3.5 %s (%d) does not preserve quantization groups across TP world size %d", name, value, world)
			}
		}
	}
	m.TP = tp
	return nil
}

// shardProjectionSections shards each logical output section independently.
// GatedDeltaNet packs [q | k | v | z] and [beta | alpha] along rows; a single
// contiguous shard of the packed tensor would cut through those boundaries.
func shardProjectionSections(layer nn.LinearLayer, sections []int32, tp *nn.TensorParallel) (nn.LinearLayer, error) {
	if layer == nil || tp == nil {
		return layer, nil
	}
	world, rank := int32(tp.World), int32(tp.Rank)
	rows := func(a *mlx.Array, total, base int32) (*mlx.Array, error) {
		if a == nil {
			return nil, nil
		}
		if total%world != 0 {
			return nil, fmt.Errorf("projection rows (%d) are not divisible by TP world size %d", total, world)
		}
		width := total / world
		start := base + rank*width
		return mlx.Contiguous(a.SliceAxis(0, int(start), int(start+width)), false), nil
	}
	concat := func(parts []*mlx.Array) *mlx.Array {
		nonNil := make([]*mlx.Array, 0, len(parts))
		for _, part := range parts {
			if part != nil {
				nonNil = append(nonNil, part)
			}
		}
		if len(nonNil) == 0 {
			return nil
		}
		return mlx.Concatenate(nonNil, 0)
	}

	switch l := layer.(type) {
	case *nn.Linear:
		weights := make([]*mlx.Array, 0, len(sections))
		biases := make([]*mlx.Array, 0, len(sections))
		var base int32
		for _, size := range sections {
			w, err := rows(l.Weight, size, base)
			if err != nil {
				return nil, err
			}
			b, err := rows(l.Bias, size, base)
			if err != nil {
				return nil, err
			}
			weights = append(weights, w)
			biases = append(biases, b)
			base += size
		}
		return nn.NewLinear(concat(weights), concat(biases)), nil
	case *nn.QuantizedLinear:
		weights := make([]*mlx.Array, 0, len(sections))
		scales := make([]*mlx.Array, 0, len(sections))
		qbiases := make([]*mlx.Array, 0, len(sections))
		biases := make([]*mlx.Array, 0, len(sections))
		globals := make([]*mlx.Array, 0, len(sections))
		var globalScalar *mlx.Array
		var total int32
		for _, size := range sections {
			total += size
		}
		var base int32
		for _, size := range sections {
			w, err := rows(l.Weight, size, base)
			if err != nil {
				return nil, err
			}
			s, err := rows(l.Scales, size, base)
			if err != nil {
				return nil, err
			}
			qb, err := rows(l.QBiases, size, base)
			if err != nil {
				return nil, err
			}
			b, err := rows(l.Bias, size, base)
			if err != nil {
				return nil, err
			}
			var g *mlx.Array
			if l.GlobalScale != nil && l.GlobalScale.Size() > 1 {
				if l.GlobalScale.Size() != int(total) {
					return nil, fmt.Errorf("global scale has %d rows, want %d", l.GlobalScale.Size(), total)
				}
				g, err = rows(l.GlobalScale, size, base)
				if err != nil {
					return nil, err
				}
			} else if l.GlobalScale != nil {
				g = nil
				globalScalar = l.GlobalScale
			}
			weights = append(weights, w)
			scales = append(scales, s)
			qbiases = append(qbiases, qb)
			biases = append(biases, b)
			globals = append(globals, g)
			base += size
		}
		global := globalScalar
		if global == nil {
			global = concat(globals)
		}
		return &nn.QuantizedLinear{
			Weight:      concat(weights),
			Scales:      concat(scales),
			QBiases:     concat(qbiases),
			Bias:        concat(biases),
			GlobalScale: global,
			GroupSize:   l.GroupSize,
			Bits:        l.Bits,
			Mode:        l.Mode,
		}, nil
	default:
		return nil, fmt.Errorf("unsupported TP projection type %T", layer)
	}
}
