package xgoboost

import (
	"bytes"
	"math"
	"testing"
)

func TestDeterministic(t *testing.T) {
	methods(t, func(t *testing.T, method TreeMethod) {
		r := newRNG(51)
		X := uniformX(r, 3000, 6, -1, 1)
		y := label(X, func(x []float64) float64 { return x[0]*x[1] + x[2] + 0.1*r.NormFloat64() })
		p := DefaultParams()
		p.Method = method
		p.Rounds = 30
		p.Subsample = 0.7
		p.ColSample = 0.5
		p.Monotone = []int{0, 0, 1, 0, 0, 0}
		p.Seed = 42

		p.Workers = 1
		a := marshal(t, mustTrain(t, X, y, nil, p))
		p.Workers = 8
		b := marshal(t, mustTrain(t, X, y, nil, p))
		c := marshal(t, mustTrain(t, X, y, nil, p))
		if !bytes.Equal(a, b) || !bytes.Equal(b, c) {
			t.Fatal("same seed, different models")
		}
		p.Seed = 43
		if bytes.Equal(a, marshal(t, mustTrain(t, X, y, nil, p))) {
			t.Fatal("different seeds should sample differently")
		}
	})
}

func TestEarlyStopping(t *testing.T) {
	r := newRNG(52)
	gen := func(n int) ([][]float64, []float64) {
		X := uniformX(r, n, 5, 0, 1)
		return X, label(X, func(x []float64) float64 { return x[0] + r.NormFloat64() })
	}
	X, y := gen(400)
	vX, vy := gen(400)
	p := DefaultParams()
	p.Rounds = 1000
	p.LearningRate = 0.3
	p.MaxDepth = 8
	p.MinChildWeight = 0
	p.Validation = &ValidationSet{X: vX, Y: vy}
	p.EarlyStoppingRounds = 15
	m := mustTrain(t, X, y, nil, p)
	if m.BestIteration < 0 || m.BestIteration > 200 {
		t.Fatalf("best iteration %d: noisy data should overfit early", m.BestIteration)
	}
	if len(m.Trees) != m.BestIteration+1 {
		t.Fatalf("%d trees kept, best iteration %d", len(m.Trees), m.BestIteration)
	}
	raw := make([]float64, len(vX))
	for i, x := range vX {
		raw[i] = m.PredictRaw(x)
	}
	if s := p.Loss.Metric(vy, raw, nil); math.Abs(s-m.BestScore) > 1e-9 {
		t.Errorf("kept model scores %v on validation, recorded best %v", s, m.BestScore)
	}

	// Without early stopping every round is kept but the best is still
	// reported.
	p.EarlyStoppingRounds = 0
	p.Rounds = 100
	full := mustTrain(t, X, y, nil, p)
	if len(full.Trees) != 100 || full.BestIteration != m.BestIteration {
		t.Errorf("%d trees, best %d (early-stopped best %d)", len(full.Trees), full.BestIteration, m.BestIteration)
	}
}

func TestWeights(t *testing.T) {
	// Two contradictory copies of every row; the heavy copy should win.
	r := newRNG(53)
	X0 := uniformX(r, 300, 2, 0, 1)
	var X [][]float64
	var y, w []float64
	for _, x := range X0 {
		X = append(X, x, x)
		y = append(y, 1, -1)
		w = append(w, 9, 1)
	}
	p := DefaultParams()
	p.Rounds = 200
	m := mustTrain(t, X, y, w, p)
	if v := m.Predict(X0[0]); math.Abs(v-0.8) > 0.05 {
		t.Errorf("weighted mean is 0.8, predicted %v", v)
	}
	// Zero-weight rows are ignored.
	w2 := make([]float64, len(w))
	for i := range w2 {
		if i%2 == 0 {
			w2[i] = 1
		}
	}
	m = mustTrain(t, X, y, w2, p)
	if v := m.Predict(X0[0]); math.Abs(v-1) > 0.05 {
		t.Errorf("zero-weighted rows moved the prediction to %v", v)
	}
}

func TestFeatureImportance(t *testing.T) {
	r := newRNG(54)
	X := uniformX(r, 2000, 4, 0, 1)
	y := label(X, func(x []float64) float64 { return 5*x[2] + x[0] + 0.01*r.NormFloat64() })
	m := mustTrain(t, X, y, nil, DefaultParams())
	g := m.FeatureImportance(TotalGain)
	if !(g[2] > g[0] && g[0] > g[1] && g[0] > g[3]) {
		t.Errorf("gain importance %v: want feature 2 first, then 0", g)
	}
	n := m.FeatureImportance(SplitCount)
	total := 0.0
	for _, v := range n {
		total += v
	}
	if total == 0 {
		t.Error("no splits counted")
	}
}

func TestParamsValidation(t *testing.T) {
	X := [][]float64{{1, 2}, {2, 3}, {3, 4}}
	y := []float64{1, 2, 3}
	type tc struct {
		X [][]float64
		y []float64
		w []float64
		p func(*Params)
	}
	nop := func(*Params) {}
	cases := map[string]tc{
		"no rows":           {nil, nil, nil, nop},
		"no features":       {[][]float64{{}}, []float64{1}, nil, nop},
		"ragged":            {[][]float64{{1, 2}, {1}}, []float64{1, 2}, nil, nop},
		"label count":       {X, []float64{1}, nil, nop},
		"NaN label":         {X, []float64{1, math.NaN(), 3}, nil, nop},
		"Inf label":         {X, []float64{1, math.Inf(1), 3}, nil, nop},
		"weight count":      {X, y, []float64{1}, nop},
		"negative weight":   {X, y, []float64{1, -1, 1}, nop},
		"NaN weight":        {X, y, []float64{1, math.NaN(), 1}, nop},
		"zero weights":      {X, y, []float64{0, 0, 0}, nop},
		"rounds":            {X, y, nil, func(p *Params) { p.Rounds = -1 }},
		"learning rate":     {X, y, nil, func(p *Params) { p.LearningRate = -0.1 }},
		"depth":             {X, y, nil, func(p *Params) { p.MaxDepth = -1 }},
		"lambda":            {X, y, nil, func(p *Params) { p.Lambda = math.NaN() }},
		"min child weight":  {X, y, nil, func(p *Params) { p.MinChildWeight = -1 }},
		"gamma":             {X, y, nil, func(p *Params) { p.MinSplitGain = -1 }},
		"monotone length":   {X, y, nil, func(p *Params) { p.Monotone = []int{1} }},
		"monotone value":    {X, y, nil, func(p *Params) { p.Monotone = []int{2, 0} }},
		"subsample":         {X, y, nil, func(p *Params) { p.Subsample = 1.5 }},
		"colsample":         {X, y, nil, func(p *Params) { p.ColSample = -0.5 }},
		"bins":              {X, y, nil, func(p *Params) { p.MaxBins = 1 }},
		"method":            {X, y, nil, func(p *Params) { p.Method = 9 }},
		"es without valid":  {X, y, nil, func(p *Params) { p.EarlyStoppingRounds = 5 }},
		"valid width":       {X, y, nil, func(p *Params) { p.Validation = &ValidationSet{X: [][]float64{{1}}, Y: []float64{1}} }},
		"valid empty":       {X, y, nil, func(p *Params) { p.Validation = &ValidationSet{} }},
		"valid label count": {X, y, nil, func(p *Params) { p.Validation = &ValidationSet{X: X, Y: y[:1]} }},
		"valid margin len":  {X, y, nil, func(p *Params) { p.Validation = &ValidationSet{X: X, Y: y, BaseMargin: []float64{1}} }},
		"valid margin NaN":  {X, y, nil, func(p *Params) { p.Validation = &ValidationSet{X: X, Y: y, BaseMargin: []float64{0, math.NaN(), 0}} }},
		"alpha neg":         {X, y, nil, func(p *Params) { p.Alpha = -0.1 }},
		"alpha NaN":         {X, y, nil, func(p *Params) { p.Alpha = math.NaN() }},
		"parallel neg":      {X, y, nil, func(p *Params) { p.NumParallelTree = -1 }},
		"margin len":        {X, y, nil, func(p *Params) { p.BaseMargin = []float64{1} }},
		"margin Inf":        {X, y, nil, func(p *Params) { p.BaseMargin = []float64{0, math.Inf(1), 0} }},
		"workers":           {X, y, nil, func(p *Params) { p.Workers = -2 }},
	}
	for name, c := range cases {
		p := DefaultParams()
		c.p(&p)
		if _, err := Train(c.X, c.y, c.w, p); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
	// The zero Params is valid.
	if _, err := Train(X, y, nil, Params{}); err != nil {
		t.Errorf("zero Params: %v", err)
	}
}

// Degenerate inputs: one row, constant labels, constant features.
func TestDegenerate(t *testing.T) {
	methods(t, func(t *testing.T, method TreeMethod) {
		p := DefaultParams()
		p.Method = method
		m := mustTrain(t, [][]float64{{1}}, []float64{3}, nil, p)
		if v := m.Predict([]float64{1}); math.Abs(v-3) > 1e-9 {
			t.Errorf("one row: %v", v)
		}
		X := [][]float64{{1, 5}, {1, 6}, {1, 7}, {1, 8}}
		m = mustTrain(t, X, []float64{2, 2, 2, 2}, nil, p)
		if v := m.Predict([]float64{1, 100}); math.Abs(v-2) > 1e-9 {
			t.Errorf("constant labels: %v", v)
		}
		m = mustTrain(t, [][]float64{{1}, {1}, {1}}, []float64{1, 2, 3}, nil, p)
		if v := m.Predict([]float64{1}); math.Abs(v-2) > 1e-6 {
			t.Errorf("constant feature: %v", v)
		}
	})
}

func TestBaseMargin(t *testing.T) {
	r := newRNG(101)
	X := uniformX(r, 800, 2, -1, 1)
	prior := make([]float64, len(X))
	y := make([]float64, len(X))
	for i, x := range X {
		prior[i] = 10*x[1] + 5 // prior captures x1 + offset
		y[i] = prior[i] + 3*x[0] + 0.05*r.NormFloat64()
	}
	Xv := uniformX(newRNG(102), 200, 2, -1, 1)
	vp := make([]float64, len(Xv))
	yv := make([]float64, len(Xv))
	for i, x := range Xv {
		vp[i] = 10*x[1] + 5
		yv[i] = vp[i] + 3*x[0]
	}

	p := DefaultParams()
	p.Rounds = 120
	p.MaxDepth = 4
	p.BaseMargin = prior
	p.Monotone = []int{+1, 0}
	p.Validation = &ValidationSet{X: Xv, Y: yv, BaseMargin: vp}
	p.EarlyStoppingRounds = 15
	m := mustTrain(t, X, y, nil, p)

	if m.BaseScore != 0 {
		t.Fatalf("BaseScore = %v, want 0 when BaseMargin is set", m.BaseScore)
	}
	preds := m.PredictBatchWithMargin(Xv, vp)
	if e := rmse(preds, yv); e > 0.15 {
		t.Errorf("PredictBatchWithMargin RMSE = %v, want <= 0.15", e)
	}
	// Pure residual prediction should track 3*x[0] regardless of x[1].
	if got := m.PredictRaw([]float64{0.5, -0.9}); math.Abs(got-1.5) > 0.25 {
		t.Errorf("residual PredictRaw([0.5, -0.9]) = %v, want near 1.5", got)
	}
	if got := m.PredictWithMargin([]float64{0.5, -0.9}, -4.0); math.Abs(got-(-2.5)) > 0.25 {
		t.Errorf("PredictWithMargin = %v, want near -2.5", got)
	}
}

func TestNumParallelTree(t *testing.T) {
	r := newRNG(201)
	f := func(x []float64) float64 { return 2*x[0] - x[1] + x[0]*x[1] }
	X := uniformX(r, 800, 2, -1, 1)
	y := label(X, func(x []float64) float64 { return f(x) + 0.2*r.NormFloat64() })
	Xv := uniformX(newRNG(202), 300, 2, -1, 1)
	yv := label(Xv, f)

	// Boosted random forest with early stopping and monotonicity.
	p := DefaultParams()
	p.Rounds = 60
	p.NumParallelTree = 4
	p.Subsample = 0.75
	p.ColSample = 0.8
	p.MaxDepth = 4
	p.Monotone = []int{+1, -1}
	p.Seed = 77
	p.Validation = &ValidationSet{X: Xv, Y: yv}
	p.EarlyStoppingRounds = 10
	m := mustTrain(t, X, y, nil, p)

	wantTrees := (m.BestIteration + 1) * p.NumParallelTree
	if len(m.Trees) != wantTrees {
		t.Fatalf("len(Trees) = %d, want %d (BestIteration=%d, K=%d)", len(m.Trees), wantTrees, m.BestIteration, p.NumParallelTree)
	}
	checkMonotone(t, m, p.Monotone, -1, 1)
	if e := rmse(m.PredictBatch(Xv), yv); e > 0.25 {
		t.Errorf("boosted RF test RMSE = %v, want <= 0.25", e)
	}

	// Deterministic across repeated runs with same seed.
	m2 := mustTrain(t, X, y, nil, p)
	for i, x := range Xv[:20] {
		if m.Predict(x) != m2.Predict(x) {
			t.Fatalf("non-deterministic at row %d: %v vs %v", i, m.Predict(x), m2.Predict(x))
		}
	}

	// Pure monotone Random Forest (Rounds=1, LearningRate=1, NumParallelTree=20).
	rf := DefaultParams()
	rf.Rounds = 1
	rf.LearningRate = 1.0
	rf.NumParallelTree = 20
	rf.Subsample = 0.75
	rf.MaxDepth = 5
	rf.Monotone = []int{+1, -1}
	rf.Seed = 88
	mrf := mustTrain(t, X, y, nil, rf)
	if len(mrf.Trees) != 20 {
		t.Fatalf("pure RF len(Trees) = %d, want 20", len(mrf.Trees))
	}
	checkMonotone(t, mrf, rf.Monotone, -1, 1)
	if e := rmse(mrf.PredictBatch(Xv), yv); e > 0.35 {
		t.Errorf("pure monotone RF test RMSE = %v, want <= 0.35", e)
	}
}

func TestAlphaL1Regularization(t *testing.T) {
	methods(t, func(t *testing.T, method TreeMethod) {
		r := newRNG(301)
		X := uniformX(r, 400, 2, -1, 1)
		y := label(X, func(x []float64) float64 { return 2*x[0] + 0.1*r.NormFloat64() })

		// Extreme Alpha shrinks every leaf gradient to 0, leaving predictions at BaseScore.
		pHigh := DefaultParams()
		pHigh.Method = method
		pHigh.Rounds = 20
		pHigh.Alpha = 1e6
		mHigh := mustTrain(t, X, y, nil, pHigh)
		for _, x := range X[:10] {
			if math.Abs(mHigh.Predict(x)-mHigh.BaseScore) > 1e-12 {
				t.Fatalf("high Alpha leaf not shrunk to 0: pred=%v base=%v", mHigh.Predict(x), mHigh.BaseScore)
			}
		}

		// Moderate Alpha with Monotone still learns accurately and stays monotone.
		pMod := DefaultParams()
		pMod.Method = method
		pMod.Rounds = 60
		pMod.Alpha = 2.0
		pMod.Lambda = 1.0
		pMod.Monotone = []int{+1, 0}
		mMod := mustTrain(t, X, y, nil, pMod)
		checkMonotone(t, mMod, pMod.Monotone, -1, 1)
		if e := rmse(mMod.PredictBatch(X), y); e > 0.25 {
			t.Errorf("Alpha=2.0 RMSE = %v, want <= 0.25", e)
		}
	})
}
