//go:build linux && amd64

package main

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

func readPHC(clockID int32) error {
	var ts syscall.Timespec
	_, _, errno := syscall.Syscall(syscall.SYS_CLOCK_GETTIME, uintptr(clockID), uintptr(unsafe.Pointer(&ts)), 0)
	if errno != 0 {
		return errno
	}
	return nil
}

func cpuTime() time.Duration {
	var r syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &r); err != nil {
		panic(err)
	}
	return time.Duration(r.Utime.Nano() + r.Stime.Nano())
}

type samples struct {
	elapsed, cpu  time.Duration
	gaps, calls   []time.Duration
	ticks, errors int
}

func measure(clockID int32, read bool) samples {
	s := samples{gaps: make([]time.Duration, 0, 5200), calls: make([]time.Duration, 0, 5200)}
	start := time.Now()
	cpuStart := cpuTime()
	ticker := time.NewTicker(time.Millisecond)
	defer ticker.Stop()
	var last time.Time
	for range ticker.C {
		before := time.Now()
		if read {
			if err := readPHC(clockID); err != nil {
				if s.errors == 0 {
					fmt.Printf("periodic read error: %v\n", err)
				}
				s.errors++
			}
		}
		after := time.Now()
		if read {
			s.calls = append(s.calls, after.Sub(before))
		}
		if !last.IsZero() {
			s.gaps = append(s.gaps, after.Sub(last))
		}
		last = after
		s.ticks++
		if after.Sub(start) >= 5*time.Second {
			break
		}
	}
	s.cpu, s.elapsed = cpuTime()-cpuStart, time.Since(start)
	return s
}

func (s *samples) add(t samples) {
	s.elapsed += t.elapsed
	s.cpu += t.cpu
	s.ticks += t.ticks
	s.errors += t.errors
	s.gaps = append(s.gaps, t.gaps...)
	s.calls = append(s.calls, t.calls...)
}

func quantiles(d []time.Duration) string {
	sort.Slice(d, func(i, j int) bool { return d[i] < d[j] })
	at := func(q float64) time.Duration { return d[int(math.Ceil(q*float64(len(d))))-1] }
	return fmt.Sprintf("p50=%s p99=%s max=%s", at(0.50), at(0.99), at(1))
}

func main() {
	devices, err := filepath.Glob("/sys/class/ptp/ptp*/clock_name")
	if err != nil {
		panic(err)
	}
	var path string
	for _, file := range devices {
		data, err := os.ReadFile(file)
		if err != nil {
			panic(err)
		}
		name := strings.TrimSpace(string(data))
		node := filepath.Join("/dev", filepath.Base(filepath.Dir(file)))
		fmt.Printf("device=%s clock_name=%s\n", node, name)
		if name == "hyperv" {
			path = node
		}
	}
	if path == "" {
		fmt.Println("RESULT no Hyper-V PTP device")
		return
	}
	fd, err := os.Open(path)
	if err != nil {
		panic(err)
	}
	defer fd.Close()
	clockID := (^int32(fd.Fd()) << 3) | 3
	if err := readPHC(clockID); err != nil {
		panic(err)
	}
	fmt.Printf("RESULT readable %s\n", path)
	var totals [2]samples
	for _, mode := range []int{0, 1, 1, 0, 1, 0, 0, 1} {
		s := measure(clockID, mode == 1)
		totals[mode].add(s)
		fmt.Printf("block mode=%d ticks=%d elapsed=%s cpu=%s errors=%d\n", mode, s.ticks, s.elapsed, s.cpu, s.errors)
	}
	for mode, s := range totals {
		fmt.Printf("total mode=%d ticks=%d rate=%.1f/s cpu=%.4f%%_of_one_core interval %s errors=%d\n", mode, s.ticks, float64(s.ticks)/s.elapsed.Seconds(), 100*float64(s.cpu)/float64(s.elapsed), quantiles(s.gaps), s.errors)
		if len(s.calls) > 0 {
			fmt.Println("clock_gettime duration", quantiles(s.calls))
		}
	}
	if totals[1].errors > 0 {
		os.Exit(1)
	}
}
