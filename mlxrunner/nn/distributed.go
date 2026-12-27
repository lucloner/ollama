package nn

import (
	"fmt"
	"os"

	"github.com/ollama/ollama/mlx"
)

// TensorParallel describes this process's rank in an MLX collective group.
type TensorParallel struct {
	Group *mlx.DistributedGroup
	Rank  int
	World int
}

func NewTensorParallel(group *mlx.DistributedGroup) *TensorParallel {
	if group == nil || group.Size() <= 1 {
		return nil
	}
	return &TensorParallel{Group: group, Rank: group.Rank(), World: group.Size()}
}

// ShardTensor returns this rank's contiguous partition along axis.
func ShardTensor(t *mlx.Array, axis, rank, world int) *mlx.Array {
	if t == nil || world <= 1 {
		return t
	}
	if rank < 0 || rank >= world {
		panic(fmt.Sprintf("invalid TP rank %d for world size %d", rank, world))
	}
	dims := t.Dims()
	if axis < 0 || axis >= len(dims) || dims[axis]%world != 0 {
		panic(fmt.Sprintf("cannot shard shape %v axis %d across %d ranks", dims, axis, world))
	}
	width := dims[axis] / world
	return mlx.Contiguous(t.SliceAxis(axis, rank*width, (rank+1)*width), false)
}

func (tp *TensorParallel) Shard(t *mlx.Array, axis int) *mlx.Array {
	if tp == nil {
		return t
	}
	return ShardTensor(t, axis, tp.Rank, tp.World)
}

// ColumnParallelLinear computes a local output partition. The caller combines
// partitions with DistributedAllGather when a full-width output is required.
type ColumnParallelLinear struct {
	LinearLayer
}

// RowParallelLinear computes a local partial output and sums it across ranks.
// Bias is applied after the reduction so it is not multiplied by world size.
type RowParallelLinear struct {
	// Exported fields are intentional: mlx.Collect retains arrays through
	// exported struct fields when the model's load scope closes.
	Local  LinearLayer
	Bias   *mlx.Array
	Group  *mlx.DistributedGroup
	OutDim int32
	Name   string
}

func NewRowParallelLinear(local LinearLayer, bias *mlx.Array, group *mlx.DistributedGroup, outputDim int32) *RowParallelLinear {
	return &RowParallelLinear{Local: local, Bias: bias, Group: group, OutDim: outputDim}
}

func (l *RowParallelLinear) Forward(x *mlx.Array) *mlx.Array {
	localOut := mlx.Contiguous(l.Local.Forward(x), false)
	if os.Getenv("OLLAMA_MLX_TP_DEBUG") == "1" {
		fmt.Fprintf(os.Stderr, "[tp-go] rank=%d row=%s stream=%s x=%v out=%v\n", l.Group.Rank(), l.Name, mlx.DefaultStream().LogValue(), x.Dims(), localOut.Dims())
	}
	// Keep the reduction lazy. The layer's output is consumed by the next op,
	// which gives MLX the dependency edge needed to order collectives without
	// forcing a full synchronization after every projection.
	out := mlx.DistributedAllSum(localOut, l.Group, mlx.DefaultStream())
	if l.Bias != nil {
		out = out.Add(l.Bias)
	}
	return out
}

func (l *RowParallelLinear) OutputDim() int32 { return l.OutDim }

// ShardLinear returns a local linear view. Column sharding keeps the local
// output bias. Row sharding removes it and returns it separately so the caller
// can add it once after the cross-rank reduction.
func ShardLinear(layer LinearLayer, axis int, tp *TensorParallel) (local LinearLayer, bias *mlx.Array, outputDim int32) {
	if layer == nil || tp == nil {
		return layer, nil, 0
	}
	outputDim = layer.OutputDim()
	switch l := layer.(type) {
	case *Linear:
		bias = l.Bias
		if axis == 1 {
			bias, l.Bias = l.Bias, nil
		}
		l.Weight = tp.Shard(l.Weight, axis)
		if axis == 0 {
			l.Bias = tp.Shard(l.Bias, axis)
		}
		return l, bias, outputDim
	case *QuantizedLinear:
		bias = l.Bias
		if axis == 1 {
			bias, l.Bias = l.Bias, nil
		}
		l.Weight = tp.Shard(l.Weight, axis)
		l.Scales = tp.Shard(l.Scales, axis)
		l.QBiases = tp.Shard(l.QBiases, axis)
		if axis == 0 && l.GlobalScale != nil && l.GlobalScale.Size() == int(outputDim) {
			l.GlobalScale = tp.Shard(l.GlobalScale, 0)
		}
		return l, bias, outputDim
	default:
		panic(fmt.Sprintf("unsupported TP linear type %T", layer))
	}
}
