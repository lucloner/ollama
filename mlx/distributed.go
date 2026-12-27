package mlx

// #include "generated.h"
// #include <stdlib.h>
import "C"

import (
	"unsafe"
)

// DistributedGroup wraps an MLX collective communication group.
type DistributedGroup struct {
	ctx C.mlx_distributed_group
}

// DistributedIsAvailable reports whether an MLX distributed backend is available.
// An empty backend checks the default "any" backend.
func DistributedIsAvailable(backend string) bool {
	var cBackend *C.char
	if backend != "" {
		cBackend = C.CString(backend)
		defer C.free(unsafe.Pointer(cBackend))
	}
	return bool(mlxCheck(C.mlx_distributed_is_available(cBackend)))
}

// DistributedInit initializes an MLX distributed group.
func DistributedInit(strict bool, backend string) (*DistributedGroup, error) {
	cBackend := C.CString(backend)
	defer C.free(unsafe.Pointer(cBackend))
	group := &DistributedGroup{}
	mlxCheck(C.mlx_distributed_init(&group.ctx, C.bool(strict), cBackend))
	return group, nil
}

// Rank returns this process's rank in the group.
func (g *DistributedGroup) Rank() int {
	var rank C.int
	mlxCheck(C.mlx_distributed_group_get_rank(&rank, g.ctx))
	return int(rank)
}

// Size returns the number of ranks in the group.
func (g *DistributedGroup) Size() int {
	var size C.int
	mlxCheck(C.mlx_distributed_group_get_size(&size, g.ctx))
	return int(size)
}

// Full creates a float32 array of the requested shape on stream's device.
func Full(shape []int, value float32, stream Stream) *Array {
	cShape := make([]C.int, len(shape))
	for i, dim := range shape {
		cShape[i] = C.int(dim)
	}
	vals := FromValue(value)
	out := New("full")
	mlxCheck(C.mlx_full(
		&out.ctx,
		unsafe.SliceData(cShape),
		C.size_t(len(cShape)),
		vals.ctx,
		C.mlx_dtype(DTypeFloat32),
		stream.ctx))
	return out
}

// DistributedAllSum returns the element-wise sum of input across the group.
func DistributedAllSum(input *Array, group *DistributedGroup, stream Stream) *Array {
	out := New("distributed all sum")
	mlxCheck(C.mlx_distributed_all_sum(&out.ctx, input.ctx, group.ctx, stream.ctx))
	return out
}

// DistributedAllGather concatenates input from every rank along the first axis.
func DistributedAllGather(input *Array, group *DistributedGroup, stream Stream) *Array {
	out := New("distributed all gather")
	mlxCheck(C.mlx_distributed_all_gather(&out.ctx, input.ctx, group.ctx, stream.ctx))
	return out
}

// DistributedClearBackends releases cached distributed groups and communicators.
// Call this before process shutdown so NCCL teardown runs on a live CUDA context.
func DistributedClearBackends() {
	mlxCheck(C.mlx_distributed_clear_backends())
}

// Close releases the distributed group.
func (g *DistributedGroup) Close() {
	if g == nil || g.ctx.ctx == nil {
		return
	}
	mlxCheck(C.mlx_distributed_group_free(g.ctx))
	g.ctx.ctx = nil
}
