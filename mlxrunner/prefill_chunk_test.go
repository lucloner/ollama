package mlxrunner

import (
	"runtime"
	"testing"
)

func TestPrefillChunkSizeOverride(t *testing.T) {
	t.Setenv("OLLAMA_MLX_PREFILL_CHUNK_SIZE", "777")
	if got := prefillChunkSize(); got != 777 {
		t.Fatalf("prefillChunkSize() = %d, want 777", got)
	}
}

func TestPrefillChunkSizeWindowsTPDefault(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("Windows TP default")
	}
	t.Setenv("OLLAMA_MLX_PREFILL_CHUNK_SIZE", "")
	t.Setenv("OLLAMA_MLX_TENSOR_PARALLEL", "2")
	if got := prefillChunkSize(); got != 512 {
		t.Fatalf("prefillChunkSize() = %d, want 512 for Windows TP", got)
	}
	t.Setenv("OLLAMA_MLX_TENSOR_PARALLEL", "1")
	if got := prefillChunkSize(); got != 2048 {
		t.Fatalf("prefillChunkSize() = %d, want 2048 for single rank", got)
	}
}
