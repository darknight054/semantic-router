package modelservice

import (
	"errors"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func poolOf(runtimes ...*probedRuntime) config.ModelDeployment {
	declaration := config.ModelDeployment{Provider: config.ModelRuntimeProvider, Artifact: poolArtifact}
	for _, r := range runtimes {
		declaration.Replicas = append(declaration.Replicas, config.ModelReplica{Endpoint: r.url, Model: "worker"})
	}
	return declaration
}

func deploymentGauge(name string) float64 {
	return testutil.ToFloat64(readyGauge.WithLabelValues(name))
}

// eventuallyDeployment waits on the gauge alone: a call or a status read would
// update it.
func eventuallyDeployment(t *testing.T, when string, want float64) {
	t.Helper()
	eventually(t, when, func() bool { return deploymentGauge(t.Name()) == want })
}

func probeAll(lease *Lease) {
	for _, g := range lease.groups {
		g.requestProbe()
	}
}

func TestIdlePoolReportsItsReadiness(t *testing.T) {
	a, b, manager := newProbedRuntime(t), newProbedRuntime(t), readinessManager(t)
	a.SetReady("worker", false)
	b.SetReady("worker", false)
	lease, _ := acquireOne(t, manager, poolOf(a, b))
	if got := deploymentGauge(t.Name()); got != 0 {
		t.Fatalf("starting pool ready = %v, want 0", got)
	}
	a.SetReady("worker", true)
	probeAll(lease)
	eventuallyDeployment(t, "one ready replica", 1)

	b.SetReady("worker", true)
	probeAll(lease)
	eventually(t, "both replicas", func() bool { return lease.groups[0].everyReady() && lease.groups[1].everyReady() })
	a.SetReady("worker", false)
	probeAll(lease)
	eventually(t, "the first loss", func() bool { return !lease.groups[0].everyReady() || !lease.groups[1].everyReady() })
	if got := deploymentGauge(t.Name()); got != 1 {
		t.Fatalf("degraded pool ready = %v, want 1", got)
	}

	b.SetReady("worker", false)
	probeAll(lease)
	eventuallyDeployment(t, "the last loss", 0)
	b.SetReady("worker", true)
	probeAll(lease)
	eventuallyDeployment(t, "the recovery", 1)
}

func TestDeploymentMovedToAPoolStaysReady(t *testing.T) {
	from, a, b, manager := newProbedRuntime(t), newProbedRuntime(t), newProbedRuntime(t), readinessManager(t)
	first, _ := acquireReady(t, manager, attachedAt(from.url, 1000))
	second, _ := acquireReady(t, manager, poolOf(a, b))
	_ = first.Close()
	if got := deploymentGauge(t.Name()); got != 1 {
		t.Fatalf("after the move: ready = %v, want 1", got)
	}
	_ = second.Close()
	if got := deploymentGauge(t.Name()); got != 0 {
		t.Fatalf("after the removal: ready = %v, want 0", got)
	}
}

func TestClosedPoolNoLongerReports(t *testing.T) {
	a, manager := newProbedRuntime(t), readinessManager(t)
	first, _ := acquireReady(t, manager, poolOf(a))
	second, g := acquireReady(t, manager, poolOf(a))
	closed := first.members[t.Name()].pool
	_ = first.Close()
	if got := deploymentGauge(t.Name()); got != 1 {
		t.Fatalf("another lease still serves: ready = %v, want 1", got)
	}
	closed.readyWorkers() // an exchange accepted before the close
	second.members[t.Name()].pool.retire()
	if got := deploymentGauge(t.Name()); got != 0 {
		t.Fatalf("no lease serves: ready = %v, want 0", got)
	}
	if len(g.pools) != 0 {
		t.Fatalf("closed pools still attached: %d", len(g.pools))
	}
}

func TestShutdownClearsPoolReadiness(t *testing.T) {
	a, b, manager := newProbedRuntime(t), newProbedRuntime(t), readinessManager(t)
	acquireReady(t, manager, poolOf(a, b))
	if err := manager.Shutdown(t.Context()); err != nil {
		t.Fatal(err)
	}
	if got := deploymentGauge(t.Name()); got != 0 {
		t.Fatalf("after shutdown: ready = %v, want 0", got)
	}
}

func TestProcessExitClearsPoolReadiness(t *testing.T) {
	_, pool := failedReplicaLease(t, 1, nil)
	worker := pool.workers[0]
	worker.member.served.card = &ModelCard{ID: "primary"}
	worker.member.served.ready.Store(true)
	pool.attach()
	if got := deploymentGauge("primary"); got != 1 {
		t.Fatalf("serving: ready = %v, want 1", got)
	}
	worker.member.group.processExited(errors.New("killed"), time.Minute)
	if got := deploymentGauge("primary"); got != 0 {
		t.Fatalf("process exited: ready = %v, want 0", got)
	}
}

func TestIdlePoolIsReadyAgainAfterBackoff(t *testing.T) {
	a, manager := newProbedRuntime(t), readinessManager(t)
	lease, _ := acquireReady(t, manager, poolOf(a))
	load := &lease.members[t.Name()].pool.workers[0].member.served.load
	load.mu.Lock()
	load.backoff = time.Now().Add(300 * time.Millisecond)
	load.mu.Unlock()
	probeAll(lease)
	eventuallyDeployment(t, "the backoff", 0)
	started := time.Now()
	eventuallyDeployment(t, "the end of the backoff", 1)
	if waited := time.Since(started); waited > readyPollInterval/2 {
		t.Fatalf("ready again after %s, want it when the backoff ends", waited)
	}
}

func TestIncompatibleReplicaDoesNotMakeAPoolReady(t *testing.T) {
	a, b, manager := newProbedRuntime(t), newProbedRuntime(t), readinessManager(t)
	declaration := poolOf(a, b)
	declaration.Artifact = "another/model"
	lease, _ := acquireOne(t, manager, declaration)
	eventually(t, "both replicas", func() bool { return lease.groups[0].everyReady() && lease.groups[1].everyReady() })
	lease.members[t.Name()].pool.publishReady()
	if got := deploymentGauge(t.Name()); got != 0 {
		t.Fatalf("incompatible pool ready = %v, want 0", got)
	}
}

func TestReplicaUnlikeItsPoolDoesNotMakeItReady(t *testing.T) {
	a, b, manager := newProbedRuntime(t), newProbedRuntime(t), readinessManager(t)
	lease, _ := acquireReady(t, manager, poolOf(a, b))
	pool := lease.members[t.Name()].pool
	pool.mu.Lock()
	baseline := *pool.baseline
	baseline.MaxInputs++
	pool.baseline = &baseline
	pool.mu.Unlock()
	pool.publishReady()
	if got := deploymentGauge(t.Name()); got != 0 {
		t.Fatalf("pool of unlike replicas ready = %v, want 0", got)
	}
}

func TestPublishingReadinessLeavesDispatchStateAlone(t *testing.T) {
	a, b, manager := newProbedRuntime(t), newProbedRuntime(t), readinessManager(t)
	lease, _ := acquireOne(t, manager, poolOf(a, b))
	eventuallyDeployment(t, "the pool", 1)
	pool := lease.members[t.Name()].pool
	pool.mu.Lock()
	defer pool.mu.Unlock()
	if pool.baseline != nil {
		t.Fatal("a health probe fixed the pool's baseline")
	}
}
