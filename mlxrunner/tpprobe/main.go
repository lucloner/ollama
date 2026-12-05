package main

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func maxDiff(a, b []float32) float32 {
	if len(a) != len(b) {
		return float32(math.Inf(1))
	}
	var d float32
	for i := range a {
		v := float32(math.Abs(float64(a[i] - b[i])))
		if v > d {
			d = v
		}
	}
	return d
}

func child(rank, port int) {
	runtime.LockOSThread()
	// Deliberately do not unlock: MLX default streams and CUDA command encoders
	// are thread-local, and a Go goroutine may otherwise migrate between calls.
	if err := mlx.CheckInit(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return
	}
	fmt.Printf("rank=%d init start\n", rank)
	mlx.SetDefaultDeviceGPUIndex(rank)
	group, err := mlx.DistributedInit(true, "nccl")
	fmt.Printf("rank=%d init done err=%v\n", rank, err)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return
	}
	world := group.Size()
	groupRank := group.Rank()
	if groupRank != rank {
		fmt.Printf("rank mismatch: env=%d group=%d\n", rank, groupRank)
		return
	}

	mlx.Scoped(func() {
		qw := mlx.Full([]int{2048, 6144}, 0.001, mlx.DefaultStream())
		packed, scales, qbiases := mlx.Quantize(qw, 64, 4, "affine")
		ql := &nn.QuantizedLinear{Weight: packed, Scales: scales, QBiases: qbiases, GroupSize: 64, Bits: 4, Mode: "affine"}
		tp := &nn.TensorParallel{Group: group, Rank: rank, World: world}
		local, _, _ := nn.ShardLinear(ql, 1, tp)
		qx := mlx.Full([]int{1, 1, 3072}, 0.01, mlx.DefaultStream()).AsType(mlx.DTypeBFloat16)
		qout := local.Forward(qx)
		mlx.Eval(qout)
		fmt.Printf("rank=%d post_nccl_init_qmm=%v\n", rank, qout.Dims())

		input := mlx.FromValues([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 2, 4)
		weight := mlx.FromValues([]float32{
			1, 0, 0, 1,
			0, 1, 1, 0,
			1, 2, 3, 4,
			4, 3, 2, 1,
		}, 4, 4)
		bias := mlx.FromValues([]float32{1, 2, 3, 4}, 4)
		full := nn.NewLinear(weight, bias)
		reference := full.Forward(input)
		mlx.Eval(reference)

		// Column parallel: output rows are sharded, then gathered on the last axis.
		localW := nn.ShardTensor(weight, 0, rank, world)
		localB := nn.ShardTensor(bias, 0, rank, world)
		column := &nn.ColumnParallelLinear{LinearLayer: nn.NewLinear(localW, localB)}
		localOut := column.Forward(input)
		fmt.Printf("rank=%d column local ready\n", rank)
		gathered := mlx.DistributedAllGather(mlx.Transpose(localOut, 1, 0), group, mlx.DefaultStream())
		fmt.Printf("rank=%d column gather queued\n", rank)
		columnOut := mlx.Contiguous(mlx.Transpose(gathered, 1, 0), false)
		mlx.Eval(columnOut)
		fmt.Printf("rank=%d column gather done\n", rank)
		cd := maxDiff(columnOut.Floats(), reference.Floats())

		// Row parallel: input columns and weight columns are sharded, then summed.
		rowW := nn.ShardTensor(weight, 1, rank, world)
		localInput := nn.ShardTensor(input, 1, rank, world)
		row := nn.NewRowParallelLinear(nn.NewLinear(rowW, nil), bias, group, 4)
		fmt.Printf("rank=%d row queued\n", rank)
		rowOut := row.Forward(localInput)
		mlx.Eval(rowOut)
		fmt.Printf("rank=%d row done\n", rank)
		rd := maxDiff(rowOut.Floats(), reference.Floats())

		bfInput := mlx.Full([]int{2048}, float32(rank+1), mlx.DefaultStream()).AsType(mlx.DTypeBFloat16)
		bfOutput := mlx.DistributedAllSum(bfInput, group, mlx.DefaultStream())
		mlx.Eval(bfOutput)
		fmt.Printf("rank=%d bf16_all_sum_first=%g\n", rank, bfOutput.AsType(mlx.DTypeFloat32).Floats()[0])
		post := mlx.Take(bfOutput, mlx.FromValues([]int32{0, 1}, 2), 0)
		mlx.Eval(post)
		fmt.Printf("rank=%d post_nccl_take=%v\n", rank, post.AsType(mlx.DTypeFloat32).Floats())

		fmt.Printf("rank=%d local_column=%v\n", rank, localOut.Floats())
		fmt.Printf("rank=%d gathered_column=%v\n", rank, columnOut.Floats())
		fmt.Printf("rank=%d reference=%v\n", rank, reference.Floats())
		ok := cd <= 1e-5 && rd <= 1e-5
		fmt.Printf("TP_RESULT rank=%d world=%d column_max_diff=%g row_max_diff=%g ok=%t\n",
			rank, world, cd, rd, ok)
	})

	// Windows NCCL teardown is unstable in this probe. The parent kills both
	// children after collecting their result lines instead of running destructors.
	for {
		time.Sleep(time.Hour)
	}
}

type childResult struct {
	rank int
	ok   bool
}

func main() {
	if len(os.Args) == 4 && os.Args[1] == "child" {
		rank, _ := strconv.Atoi(os.Args[2])
		port, _ := strconv.Atoi(os.Args[3])
		child(rank, port)
		return
	}

	port := 45740
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	procs := make([]*exec.Cmd, 2)
	results := make([]chan childResult, 2)
	scanners := make([]chan struct{}, 2)
	for rank := 0; rank < 2; rank++ {
		cmd := exec.CommandContext(ctx, os.Args[0], "child", strconv.Itoa(rank), strconv.Itoa(port))
		cmd.Env = append(os.Environ(),
			fmt.Sprintf("MLX_RANK=%d", rank), "MLX_WORLD_SIZE=2",
			"NCCL_HOST_IP=127.0.0.1", fmt.Sprintf("NCCL_PORT=%d", port),
			"NCCL_P2P_DISABLE=1", "NCCL_SHM_DISABLE=1", "NCCL_CUMEM_HOST_ENABLE=0",
			"NCCL_ALGO=Ring", "NCCL_DEBUG=WARN")
		stdout, err := cmd.StdoutPipe()
		if err != nil {
			panic(err)
		}
		cmd.Stderr = os.Stderr
		if err := cmd.Start(); err != nil {
			panic(err)
		}
		procs[rank] = cmd
		results[rank] = make(chan childResult, 1)
		scanners[rank] = make(chan struct{})
		go func(rank int, stdout io.ReadCloser, result chan<- childResult, done chan<- struct{}) {
			defer close(done)
			scanner := bufio.NewScanner(stdout)
			for scanner.Scan() {
				line := scanner.Text()
				fmt.Printf("rank=%d %s\n", rank, line)
				if strings.HasPrefix(line, "TP_RESULT ") {
					var gotRank, world int
					var columnDiff, rowDiff float64
					var ok bool
					if _, err := fmt.Sscanf(line, "TP_RESULT rank=%d world=%d column_max_diff=%g row_max_diff=%g ok=%t",
						&gotRank, &world, &columnDiff, &rowDiff, &ok); err == nil {
						result <- childResult{rank: gotRank, ok: ok}
					}
				}
			}
		}(rank, stdout, results[rank], scanners[rank])
		time.Sleep(500 * time.Millisecond)
	}

	failed := false
	for rank := 0; rank < 2; rank++ {
		select {
		case result := <-results[rank]:
			if result.rank != rank || !result.ok {
				failed = true
			}
		case <-ctx.Done():
			fmt.Fprintln(os.Stderr, "TP probe timed out")
			failed = true
		}
	}
	cancel()
	for rank := range procs {
		<-scanners[rank]
		if err := procs[rank].Wait(); err != nil && ctx.Err() == nil {
			failed = true
		}
	}
	if failed {
		os.Exit(1)
	}
	fmt.Println("TP LINEAR PROBE OK")
}
