package qwen3_5

import (
	"reflect"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func TestSetTensorParallelRejectsIndivisibleHeads(t *testing.T) {
	m := &Model{Config: &Config{
		NumAttentionHeads:     3,
		NumKeyValueHeads:      1,
		LinearNumKeyHeads:     2,
		LinearNumValueHeads:   2,
		LinearKeyHeadDim:      4,
		LinearValueHeadDim:    4,
		IntermediateSize:      8,
		HiddenSize:            8,
		HeadDim:               4,
		QuantGroupSize:        0,
		NumExperts:            0,
		MaxPositionEmbeddings: 128,
	}}
	if err := m.SetTensorParallel(&nn.TensorParallel{Rank: 0, World: 2}); err == nil {
		t.Fatal("expected indivisible attention heads to be rejected")
	}
}

func TestShardProjectionSectionsPreservesBoundaries(t *testing.T) {
	weight := mlx.FromValues([]float32{
		0, 1,
		2, 3,
		4, 5,
		6, 7,
		8, 9,
		10, 11,
	}, 6, 2)
	local, err := shardProjectionSections(nn.NewLinear(weight, nil), []int32{2, 4}, &nn.TensorParallel{Rank: 1, World: 2})
	if err != nil {
		t.Fatal(err)
	}
	got := local.(*nn.Linear).Weight
	mlx.Eval(got)
	want := []float32{2, 3, 8, 9, 10, 11}
	if values := got.Floats(); !reflect.DeepEqual(values, want) {
		t.Fatalf("sharded rows = %v, want %v", values, want)
	}
}
