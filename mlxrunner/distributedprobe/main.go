package main

import (
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/mlx"
)

func child(rank, port int) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := mlx.CheckInit(); err != nil {
		return err
	}
	if !mlx.DistributedIsAvailable("nccl") {
		return fmt.Errorf("NCCL backend unavailable")
	}
	mlx.SetDefaultDeviceGPUIndex(rank)
	group, err := mlx.DistributedInit(true, "nccl")
	if err != nil {
		return err
	}
	// Teardown order matters: the group owns a reference to the NCCL
	// communicator that the backend registry also holds. Releasing the
	// registry first drops the communicator while the group still points at
	// it, and the later group free then touches freed memory (0xc0000005).
	// Close the group first, then clear the registry.
	defer func() {
		group.Close()
		mlx.DistributedClearBackends()
	}()

	mlx.Scoped(func() {
		stream := mlx.DefaultStream()
		input := mlx.Full([]int{1}, float32(rank+1), stream)
		mlx.Eval(input)
		output := mlx.DistributedAllSum(input, group, stream)
		mlx.Eval(output)
		got := output.Float()
		fmt.Printf("rank=%d groupRank=%d groupSize=%d all_sum=%g expected=3\n",
			rank, group.Rank(), group.Size(), got)
		if got != 3 {
			os.Exit(2)
		}
	})
	return nil
}

func main() {
	if len(os.Args) == 4 && os.Args[1] == "child" {
		rank, _ := strconv.Atoi(os.Args[2])
		port, _ := strconv.Atoi(os.Args[3])
		if err := child(rank, port); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}

	port := 45730
	procs := make([]*exec.Cmd, 2)
	for rank := 0; rank < 2; rank++ {
		cmd := exec.Command(os.Args[0], "child", strconv.Itoa(rank), strconv.Itoa(port))
		cmd.Env = append(os.Environ(),
			fmt.Sprintf("MLX_RANK=%d", rank),
			"MLX_WORLD_SIZE=2",
			"NCCL_HOST_IP=127.0.0.1",
			fmt.Sprintf("NCCL_PORT=%d", port),
			"NCCL_P2P_DISABLE=1",
			"NCCL_SHM_DISABLE=1",
			"NCCL_CUMEM_HOST_ENABLE=0",
			"NCCL_ALGO=Ring",
			"NCCL_DEBUG=WARN",
		)
		cmd.Stdout = os.Stdout
		cmd.Stderr = os.Stderr
		procs[rank] = cmd
		if err := cmd.Start(); err != nil {
			panic(err)
		}
		time.Sleep(500 * time.Millisecond)
	}

	failed := false
	for _, cmd := range procs {
		if err := cmd.Wait(); err != nil {
			fmt.Fprintf(os.Stderr, "probe failed: %v\n", err)
			failed = true
		}
	}
	if failed {
		os.Exit(1)
	}
	fmt.Println(strings.Repeat("=", 20), "GO MLX DISTRIBUTED PROBE OK")
}
