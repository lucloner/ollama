package model

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// LinearFactory builds linear layers using shared tensor maps and quant defaults.
type LinearFactory struct {
	tensors          map[string]*mlx.Array
	defaultGroupSize int
	defaultBits      int
	defaultMode      string
	tensorQuant      map[string]*TensorQuantInfo
	tp               *nn.TensorParallel
}

// NewLinearFactory creates a reusable constructor for model linear layers.
func NewLinearFactory(
	tensors map[string]*mlx.Array,
	defaultGroupSize, defaultBits int,
	defaultMode string,
	tensorQuant map[string]*TensorQuantInfo,
) LinearFactory {
	return LinearFactory{
		tensors:          tensors,
		defaultGroupSize: defaultGroupSize,
		defaultBits:      defaultBits,
		defaultMode:      defaultMode,
		tensorQuant:      tensorQuant,
	}
}

// WithTensorParallel returns a factory that shards linear weights for this rank.
func (f LinearFactory) WithTensorParallel(tp *nn.TensorParallel) LinearFactory {
	f.tp = tp
	return f
}

// Make constructs a linear layer at path.
func (f LinearFactory) Make(path string) nn.LinearLayer {
	return MakeLinearLayer(
		f.tensors,
		path,
		f.defaultGroupSize,
		f.defaultBits,
		f.defaultMode,
		f.tensorQuant,
	)
}

// MakeColumn constructs an output-column-sharded linear layer.
func (f LinearFactory) MakeColumn(path string) nn.LinearLayer {
	local, _, _ := nn.ShardLinear(f.Make(path), 0, f.tp)
	if local == nil {
		return nil
	}
	if f.tp == nil {
		return local
	}
	return &nn.ColumnParallelLinear{LinearLayer: local}
}

// MakeRow constructs an input-row-sharded linear layer whose partial output is
// summed across the tensor-parallel group.
func (f LinearFactory) MakeRow(path string) nn.LinearLayer {
	local, bias, outputDim := nn.ShardLinear(f.Make(path), 1, f.tp)
	if local == nil {
		return nil
	}
	if f.tp == nil {
		return local
	}
	row := nn.NewRowParallelLinear(local, bias, f.tp.Group, outputDim)
	row.Name = path
	return row
}

// MakeLinearLayer constructs a linear layer from a tensor map.
//
// For quantized tensors (path.weight + path.weight_scale), it resolves per-tensor
// quant params via TensorQuant metadata (with shape-based affine fallback).
// For non-quantized tensors, it returns a standard nn.Linear.
func MakeLinearLayer(
	tensors map[string]*mlx.Array,
	path string,
	defaultGroupSize, defaultBits int,
	defaultMode string,
	tensorQuant map[string]*TensorQuantInfo,
) nn.LinearLayer {
	w := tensors[path+".weight"]
	if w == nil {
		return nil
	}

	scales := tensors[path+".weight_scale"]
	if scales != nil {
		qbiases := tensors[path+".weight_qbias"]
		bias := tensors[path+".bias"]

		groupSize, bits, mode := ResolveLinearQuantParams(
			defaultGroupSize,
			defaultBits,
			defaultMode,
			tensorQuant,
			path+".weight",
			w,
			scales,
		)

		globalScale, _ := ReadGlobalScale(tensors, path+".weight")

		return &nn.QuantizedLinear{
			Weight:      w,
			Scales:      scales,
			QBiases:     qbiases,
			Bias:        bias,
			GlobalScale: globalScale,
			GroupSize:   groupSize,
			Bits:        bits,
			Mode:        mode,
		}
	}

	bias := tensors[path+".bias"]
	return nn.NewLinear(w, bias)
}
