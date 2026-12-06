import React, { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  AlertTriangle,
  ArrowRight,
  ArrowUpRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Lock,
  RotateCcw,
  Sliders,
  Sparkles,
  Target,
} from 'lucide-react';

function fmt(val, decimals = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
  const n = Number(val);
  if (Math.abs(n) >= 1000) return n.toFixed(0);
  return n.toFixed(decimals);
}

export default function InterventionPanel({
  profile,
  discoveryResult,
  busyAction,
  rightTab,
  setRightTab,
  // Simulation props
  interventionVar,
  onSelectInterventionVar,
  interventionValue,
  setInterventionValue,
  simulationResult,
  setSimulationResult,
  onSimulate,
  // Optimizer props
  outcomeGoal,
  targetThreshold,
  setTargetThreshold,
  maxVariables,
  setMaxVariables,
  constraints,
  setConstraints,
  costMode,
  costUnitLabel,
  optimizationResult,
  onOptimize,
  onApplyRecommendationToGraph,
}) {
  const [showCostEditor, setShowCostEditor] = useState(false);

  const graph = discoveryResult?.graph || null;
  const baseline = discoveryResult?.baseline || {};
  const isBusy = Boolean(busyAction);
  const outcome = graph?.outcome || '';
  const ancestorsSet = useMemo(
    () => new Set(graph?.ancestors_of_outcome || []),
    [graph]
  );
  const rootSet = useMemo(
    () => new Set((graph?.root_causes || []).map((r) => r.variable)),
    [graph]
  );

  const simVariables = useMemo(() => {
    if (!graph?.nodes) return [];
    return graph.nodes
      .filter((n) => n.id !== outcome)
      .sort((a, b) => {
        const score = (x) => (rootSet.has(x.id) ? 2 : ancestorsSet.has(x.id) ? 1 : 0);
        return (
          score(b) - score(a) ||
          Math.abs(b.total_standardized_effect) - Math.abs(a.total_standardized_effect)
        );
      });
  }, [graph, outcome, rootSet, ancestorsSet]);

  const activeVarConstraint = constraints[interventionVar] || null;
  const activeVarBaseline =
    interventionVar && baseline[interventionVar] !== undefined
      ? Number(baseline[interventionVar])
      : 0;

  const sliderBounds = useMemo(() => {
    if (!activeVarConstraint) {
      return { min: activeVarBaseline - 10, max: activeVarBaseline + 10, step: 0.1 };
    }
    const min = Number(activeVarConstraint.observed_min ?? activeVarConstraint.min_bound ?? 0);
    const max = Number(activeVarConstraint.observed_max ?? activeVarConstraint.max_bound ?? 100);
    const span = Math.max(Math.abs(max - min), 1e-4);
    const step = span >= 500 ? 5 : span >= 50 ? 0.5 : span >= 5 ? 0.1 : 0.01;
    return { min, max, step };
  }, [activeVarConstraint, activeVarBaseline]);

  const comparisonChartData = useMemo(() => {
    if (!simulationResult) return [];
    return [
      {
        name: 'Baseline',
        value: Number(simulationResult.baseline_outcome),
        fill: '#FAD4EC',
      },
      {
        name: 'Post do(X)',
        value: Number(simulationResult.predicted_outcome),
        fill: '#14171D',
      },
    ];
  }, [simulationResult]);

  const updateConstraintField = (varName, field, value) => {
    setConstraints((prev) => ({
      ...prev,
      [varName]: {
        ...(prev[varName] || {}),
        [field]: value,
      },
    }));
  };

  return (
    <aside className="w-full lg:w-[378px] xl:w-[408px] shrink-0 bg-[#FFFFFF] border-t lg:border-t-0 lg:border-l border-[#E5E7EB] flex flex-col overflow-y-auto">
      <div className="p-4 space-y-4">
        {/* Section Heading */}
        <div>
          <span className="text-[10px] font-mono uppercase tracking-wider text-[#6B7280]">
            C · Intervention & Recommendation
          </span>
          <h2 className="text-sm font-bold text-[#14171D] mt-0.5">
            What-If Simulation & Min-Cost Action
          </h2>
        </div>

        {/* Clean Pill Two-Mode Switcher */}
        <div className="grid grid-cols-2 gap-1 p-1 rounded-full bg-[#F4F5F7] border border-[#E5E7EB]">
          <button
            type="button"
            onClick={() => setRightTab('simulate')}
            className={`flex items-center justify-center gap-1.5 py-1.5 px-3 rounded-full text-xs font-semibold transition-all ${
              rightTab === 'simulate'
                ? 'bg-[#14171D] text-white shadow-sm'
                : 'text-[#6B7280] hover:text-[#14171D]'
            }`}
          >
            <Sliders className="w-3.5 h-3.5" />
            <span>Simulate do(X)</span>
          </button>
          <button
            type="button"
            onClick={() => setRightTab('recommend')}
            className={`flex items-center justify-center gap-1.5 py-1.5 px-3 rounded-full text-xs font-semibold transition-all ${
              rightTab === 'recommend'
                ? 'bg-[#14171D] text-white shadow-sm'
                : 'text-[#6B7280] hover:text-[#14171D]'
            }`}
          >
            <Target className="w-3.5 h-3.5" />
            <span>Recommend</span>
          </button>
        </div>

        {!discoveryResult ? (
          <div className="rounded-2xl bg-[#F4F5F7] border border-[#E5E7EB] p-4 text-xs text-[#6B7280] leading-relaxed">
            Discover the causal graph first to enable Pearl{' '}
            <span className="font-mono font-semibold text-[#14171D]">do(X = x)</span> structural
            interventions and minimum-cost action optimization.
          </div>
        ) : rightTab === 'simulate' ? (
          /* ================================================================
             STEP 3: WHAT-IF INTERVENTION SIMULATION
             ================================================================ */
          <div className="space-y-4">
            <div className="rounded-2xl bg-[#F4F5F7] border border-[#E5E7EB] p-4 space-y-3.5">
              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label className="text-[11px] font-semibold text-[#6B7280]">
                    Intervene on Variable (X)
                  </label>
                  {interventionVar && (
                    <span
                      className={`text-[10px] font-mono font-semibold px-2 py-0.5 rounded-full ${
                        rootSet.has(interventionVar)
                          ? 'bg-[#FEE5A5] text-[#14171D]'
                          : ancestorsSet.has(interventionVar)
                            ? 'bg-[#D5E5E2] text-[#14171D]'
                            : 'bg-white text-[#6B7280]'
                      }`}
                    >
                      {rootSet.has(interventionVar)
                        ? 'Root Cause'
                        : ancestorsSet.has(interventionVar)
                          ? 'Causal Ancestor'
                          : 'Non-Ancestor'}
                    </span>
                  )}
                </div>
                <select
                  value={interventionVar}
                  onChange={(e) => onSelectInterventionVar(e.target.value)}
                  className="w-full rounded-xl bg-white border border-[#E5E7EB] px-3 py-2 text-xs font-medium text-[#14171D] focus:outline-none focus:border-[#14171D]"
                >
                  {simVariables.map((n) => (
                    <option key={n.id} value={n.id}>
                      {n.id}
                      {rootSet.has(n.id)
                        ? ' ★ Root Cause'
                        : ancestorsSet.has(n.id)
                          ? ' · Ancestor'
                          : ' · No path to Y'}
                    </option>
                  ))}
                </select>
              </div>

              {/* Value Slider & Numeric Input */}
              <div className="space-y-2">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-[#6B7280]">
                    Baseline:{' '}
                    <span className="font-mono font-semibold text-[#14171D]">
                      {fmt(activeVarBaseline)}
                      {activeVarConstraint?.unit ? ` ${activeVarConstraint.unit}` : ''}
                    </span>
                  </span>
                  <div className="flex items-center gap-1.5">
                    <span className="font-mono font-semibold text-[#14171D]">do(X) =</span>
                    <input
                      type="number"
                      step={sliderBounds.step}
                      value={interventionValue}
                      onChange={(e) => setInterventionValue(Number(e.target.value))}
                      className="w-20 rounded-xl bg-white border border-[#E5E7EB] px-2.5 py-1 text-right font-mono text-xs font-semibold text-[#14171D] focus:outline-none focus:border-[#14171D]"
                    />
                  </div>
                </div>

                <input
                  type="range"
                  min={sliderBounds.min}
                  max={sliderBounds.max}
                  step={sliderBounds.step}
                  value={Math.min(
                    sliderBounds.max,
                    Math.max(sliderBounds.min, Number(interventionValue) || 0)
                  )}
                  onChange={(e) => setInterventionValue(Number(e.target.value))}
                  className="w-full h-1.5 bg-[#E5E7EB] rounded-full cursor-pointer"
                />

                <div className="flex items-center justify-between text-[10px] font-mono text-[#6B7280]">
                  <span>min {fmt(sliderBounds.min, 1)}</span>
                  <button
                    type="button"
                    onClick={() => {
                      setInterventionValue(activeVarBaseline);
                      setSimulationResult(null);
                    }}
                    className="inline-flex items-center gap-1 text-[#14171D] hover:underline"
                  >
                    <RotateCcw className="w-2.5 h-2.5" />
                    Reset
                  </button>
                  <span>max {fmt(sliderBounds.max, 1)}</span>
                </div>
              </div>

              <button
                type="button"
                disabled={isBusy || !interventionVar}
                onClick={() => onSimulate()}
                className="w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-full bg-[#14171D] hover:bg-[#262B35] text-white text-xs font-semibold transition-colors shadow-sm disabled:opacity-40"
              >
                <Sliders className="w-3.5 h-3.5" />
                <span>Simulate Intervention</span>
              </button>
            </div>

            {/* Simulation Output */}
            {simulationResult && (
              <div className="space-y-3.5">
                {/* Pastel Bento Triad KPI Cards (Matching Reference Progress Cards) */}
                <div className="grid grid-cols-3 gap-2">
                  <div className="rounded-2xl bg-[#FAD4EC] p-3">
                    <div className="text-[10px] font-medium text-[#5B2145]">Baseline</div>
                    <div className="text-lg font-bold font-mono text-[#14171D] mt-1">
                      {fmt(simulationResult.baseline_outcome, 1)}
                    </div>
                  </div>
                  <div className="rounded-2xl bg-[#D5E5E2] p-3">
                    <div className="text-[10px] font-medium text-[#1F423B]">Predicted</div>
                    <div className="text-lg font-bold font-mono text-[#14171D] mt-1">
                      {fmt(simulationResult.predicted_outcome, 1)}
                    </div>
                  </div>
                  <div className="rounded-2xl bg-[#D8CEF4] p-3">
                    <div className="text-[10px] font-medium text-[#372863]">Causal Δ</div>
                    <div className="text-lg font-bold font-mono text-[#14171D] mt-1">
                      {simulationResult.outcome_delta > 0 ? '+' : ''}
                      {fmt(simulationResult.outcome_delta, 1)}
                    </div>
                  </div>
                </div>

                {/* Essential Recharts Comparison Card */}
                <div className="rounded-2xl bg-[#F4F5F7] border border-[#E5E7EB] p-3.5 space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-mono font-semibold text-[#14171D] truncate">
                      {simulationResult.do_expression}
                    </span>
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-white text-[#6B7280] shrink-0">
                      SCM R² {fmt(simulationResult.outcome_equation_cv_r2, 2)}
                    </span>
                  </div>

                  <div className="flex items-center justify-between text-[11px] text-[#6B7280] font-mono">
                    <span>95% Bootstrap CI</span>
                    <span className="text-[#14171D] font-semibold">
                      [{fmt(simulationResult.confidence_interval_95?.[0])},{' '}
                      {fmt(simulationResult.confidence_interval_95?.[1])}]
                    </span>
                  </div>

                  <div className="h-32 w-full bg-white rounded-xl p-2 border border-[#E5E7EB]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={comparisonChartData}
                        layout="vertical"
                        margin={{ top: 4, right: 16, left: 4, bottom: 0 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" horizontal={false} />
                        <XAxis
                          type="number"
                          tick={{ fill: '#6B7280', fontSize: 10, fontFamily: 'JetBrains Mono' }}
                          axisLine={{ stroke: '#E5E7EB' }}
                          tickLine={false}
                        />
                        <YAxis
                          type="category"
                          dataKey="name"
                          width={68}
                          tick={{ fill: '#14171D', fontSize: 11, fontWeight: 600 }}
                          axisLine={false}
                          tickLine={false}
                        />
                        <Tooltip
                          cursor={{ fill: 'rgba(20, 23, 29, 0.04)' }}
                          contentStyle={{
                            backgroundColor: '#FFFFFF',
                            border: '1px solid #E5E7EB',
                            borderRadius: 12,
                            fontSize: 11,
                            color: '#14171D',
                            boxShadow: '0 6px 18px rgba(20,23,29,0.08)',
                          }}
                          formatter={(v) => [fmt(v), outcome]}
                        />
                        {targetThreshold !== '' && !Number.isNaN(Number(targetThreshold)) && (
                          <ReferenceLine
                            x={Number(targetThreshold)}
                            stroke="#D97706"
                            strokeDasharray="4 4"
                          />
                        )}
                        <Bar dataKey="value" radius={[0, 8, 8, 0]} barSize={20}>
                          {comparisonChartData.map((entry, idx) => (
                            <Cell key={idx} fill={entry.fill} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <p className="text-[11px] leading-relaxed text-[#4B5563]">
                    {simulationResult.explanation}
                  </p>

                  {simulationResult.warnings?.length > 0 && (
                    <div className="space-y-1 pt-2 border-t border-[#E5E7EB]">
                      {simulationResult.warnings.map((w, i) => (
                        <p key={i} className="flex items-start gap-1.5 text-[11px] text-[#92400E]">
                          <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                          <span>{w}</span>
                        </p>
                      ))}
                    </div>
                  )}
                </div>

                {/* Downstream Impact Table */}
                <div className="rounded-2xl bg-[#F4F5F7] border border-[#E5E7EB] p-3.5">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-[11px] font-bold text-[#14171D]">
                      Downstream Causal Propagation
                    </span>
                    <span className="text-[10px] font-mono text-[#6B7280]">
                      Topological order
                    </span>
                  </div>
                  <div className="space-y-1.5 text-[11px]">
                    {simulationResult.variable_effects?.map((ve) => {
                      const unaffected = ve.status === 'unaffected';
                      const pillBg =
                        ve.status === 'intervened'
                          ? 'bg-[#D8CEF4]'
                          : ve.status === 'outcome'
                            ? 'bg-[#FAD4EC]'
                            : ve.status === 'downstream_affected'
                              ? 'bg-[#D5E5E2]'
                              : 'bg-white';
                      return (
                        <div
                          key={ve.variable}
                          className={`px-3 py-1.5 rounded-xl flex items-center justify-between gap-2 ${pillBg} ${
                            unaffected ? 'opacity-50' : ''
                          }`}
                        >
                          <span className="font-semibold text-[#14171D] truncate">
                            {ve.variable}
                          </span>
                          <div className="font-mono text-right shrink-0 flex items-center gap-2">
                            <span className="text-[#4B5563]">
                              {fmt(ve.baseline)} → {fmt(ve.post_intervention)}
                            </span>
                            <span className="w-14 text-right font-semibold text-[#14171D]">
                              {Math.abs(ve.delta) < 1e-5
                                ? '0.00'
                                : `${ve.delta > 0 ? '+' : ''}${fmt(ve.delta)}`}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}
          </div>
        ) : (
          /* ================================================================
             STEP 4: MINIMUM-COST FEASIBLE INTERVENTION OPTIMIZER
             ================================================================ */
          <div className="space-y-4">
            <div className="rounded-2xl bg-[#F4F5F7] border border-[#E5E7EB] p-4 space-y-3">
              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] font-semibold text-[#6B7280] mb-1">
                    Target {outcome} ({outcomeGoal === 'minimize' ? '≤' : '≥'})
                  </label>
                  <input
                    type="number"
                    step="0.5"
                    value={targetThreshold}
                    onChange={(e) => setTargetThreshold(e.target.value)}
                    className="w-full rounded-xl bg-white border border-[#E5E7EB] px-3 py-2 font-mono text-xs font-semibold text-[#14171D] focus:outline-none focus:border-[#14171D]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-semibold text-[#6B7280] mb-1">
                    Max Variables
                  </label>
                  <select
                    value={maxVariables}
                    onChange={(e) => setMaxVariables(Number(e.target.value))}
                    className="w-full rounded-xl bg-white border border-[#E5E7EB] px-3 py-2 text-xs font-medium text-[#14171D] focus:outline-none focus:border-[#14171D]"
                  >
                    <option value={1}>1 variable (single)</option>
                    <option value={2}>Up to 2 variables</option>
                    <option value={3}>Up to 3 variables</option>
                  </select>
                </div>
              </div>

              {/* Transparent Cost Policy Disclosure */}
              {!profile?.is_synthetic_demo && (
                <div className="rounded-xl bg-white border border-[#E5E7EB] px-3 py-2 text-[11px] text-[#4B5563] leading-snug">
                  <strong className="text-[#14171D]">Cost policy:</strong> No monetary costs are
                  invented for uploaded data. Leave unit costs blank to minimize standardized
                  effort (<span className="font-mono">σ</span>-shift), or define real unit costs
                  below.
                </div>
              )}

              {/* Collapsible Cost & Bounds Editor */}
              <div className="border-t border-[#E5E7EB] pt-2.5">
                <button
                  type="button"
                  onClick={() => setShowCostEditor((v) => !v)}
                  className="w-full flex items-center justify-between text-[11px] font-semibold text-[#4B5563] hover:text-[#14171D]"
                >
                  <span>
                    Actionable Constraints & Costs (
                    {profile?.is_synthetic_demo ? 'Editable Demo USD' : costUnitLabel})
                  </span>
                  {showCostEditor ? (
                    <ChevronUp className="w-3.5 h-3.5" />
                  ) : (
                    <ChevronDown className="w-3.5 h-3.5" />
                  )}
                </button>

                {showCostEditor && (
                  <div className="mt-2.5 space-y-2 max-h-56 overflow-y-auto pr-1">
                    {Object.entries(constraints).map(([varName, cfg]) => {
                      const isAncestor = ancestorsSet.has(varName);
                      const isLockedContext =
                        cfg.role === 'exogenous_context' || cfg.role === 'sensor_proxy';
                      const roleTag =
                        cfg.role === 'exogenous_context'
                          ? 'Locked · Exogenous'
                          : cfg.role === 'sensor_proxy'
                            ? 'Locked · Sensor'
                            : isAncestor
                              ? 'causal ancestor'
                              : 'non-ancestor';
                      return (
                        <div
                          key={varName}
                          title={cfg.reasoning || cfg.cost_rationale || ''}
                          className={`rounded-xl bg-white border border-[#E5E7EB] p-2.5 space-y-1.5 ${
                            !isAncestor || (!cfg.actionable && isLockedContext) ? 'opacity-65' : ''
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <label className="flex items-center gap-1.5 text-[11px] font-semibold text-[#14171D] cursor-pointer">
                              <input
                                type="checkbox"
                                checked={Boolean(cfg.actionable)}
                                onChange={(e) =>
                                  updateConstraintField(varName, 'actionable', e.target.checked)
                                }
                                className="rounded border-[#D1D5DB] accent-[#14171D]"
                              />
                              <span>{varName}</span>
                              {!cfg.actionable && isLockedContext && (
                                <Lock className="w-3 h-3 text-[#6B7280]" />
                              )}
                            </label>
                            <span
                              className={`text-[10px] font-mono px-1.5 py-0.5 rounded-full ${
                                !cfg.actionable && isLockedContext
                                  ? 'bg-[#FEE5A5] text-[#423107]'
                                  : 'text-[#6B7280]'
                              }`}
                            >
                              {roleTag}
                            </span>
                          </div>
                          {cfg.actionable && (
                            <div className="grid grid-cols-3 gap-1.5">
                              <div>
                                <span className="block text-[9px] text-[#6B7280]">Unit Cost</span>
                                <input
                                  type="number"
                                  step="0.5"
                                  placeholder="auto σ"
                                  value={cfg.unit_cost ?? ''}
                                  onChange={(e) =>
                                    updateConstraintField(
                                      varName,
                                      'unit_cost',
                                      e.target.value === '' ? null : Number(e.target.value)
                                    )
                                  }
                                  className="w-full rounded-lg bg-[#F4F5F7] border border-[#E5E7EB] px-2 py-1 font-mono text-[11px] text-[#14171D]"
                                />
                              </div>
                              <div>
                                <span className="block text-[9px] text-[#6B7280]">Min Bound</span>
                                <input
                                  type="number"
                                  step="0.1"
                                  value={cfg.min_bound ?? ''}
                                  onChange={(e) =>
                                    updateConstraintField(
                                      varName,
                                      'min_bound',
                                      Number(e.target.value)
                                    )
                                  }
                                  className="w-full rounded-lg bg-[#F4F5F7] border border-[#E5E7EB] px-2 py-1 font-mono text-[11px] text-[#14171D]"
                                />
                              </div>
                              <div>
                                <span className="block text-[9px] text-[#6B7280]">Max Bound</span>
                                <input
                                  type="number"
                                  step="0.1"
                                  value={cfg.max_bound ?? ''}
                                  onChange={(e) =>
                                    updateConstraintField(
                                      varName,
                                      'max_bound',
                                      Number(e.target.value)
                                    )
                                  }
                                  className="w-full rounded-lg bg-[#F4F5F7] border border-[#E5E7EB] px-2 py-1 font-mono text-[11px] text-[#14171D]"
                                />
                              </div>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              <button
                type="button"
                disabled={isBusy}
                onClick={onOptimize}
                className="w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-full bg-[#14171D] hover:bg-[#262B35] text-white text-xs font-semibold transition-colors shadow-sm disabled:opacity-40"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>Find Minimum-Cost Intervention</span>
              </button>
            </div>

            {/* Optimization Results */}
            {optimizationResult && (
              <div className="space-y-3">
                {optimizationResult.already_satisfied ? (
                  <div className="rounded-2xl bg-[#D5E5E2] p-4 space-y-1.5">
                    <div className="flex items-center gap-2 text-[#14171D] text-xs font-bold">
                      <CheckCircle2 className="w-4 h-4" />
                      <span>Target Already Satisfied</span>
                    </div>
                    <p className="text-[11px] text-[#28423D] leading-relaxed">
                      {optimizationResult.explanation}
                    </p>
                  </div>
                ) : !optimizationResult.feasible ? (
                  /* Honest Infeasibility Card */
                  <div className="rounded-2xl bg-[#FAD4EC] p-4 space-y-2.5">
                    <div className="flex items-center gap-2 text-[#14171D] text-xs font-bold">
                      <AlertTriangle className="w-4 h-4 shrink-0" />
                      <span>No Feasible Intervention Found</span>
                    </div>
                    <p className="text-[11px] text-[#4A1938] leading-relaxed">
                      {optimizationResult.explanation}
                    </p>
                    {optimizationResult.best_achievable_outcome !== undefined && (
                      <div className="flex items-center justify-between rounded-xl bg-white px-3 py-2 text-[11px] font-mono">
                        <span className="text-[#6B7280]">Closest achievable within bounds</span>
                        <span className="text-[#14171D] font-bold">
                          {fmt(optimizationResult.best_achievable_outcome)}
                        </span>
                      </div>
                    )}
                  </div>
                ) : (
                  /* Feasible Minimum-Cost Winner Card (Signature Butter Yellow Bento) */
                  <>
                    <div className="rounded-2xl bg-[#FEE5A5] p-4 space-y-3">
                      <div className="flex items-center justify-between gap-2">
                        <span className="inline-flex items-center gap-1.5 text-xs font-bold text-[#14171D]">
                          <CheckCircle2 className="w-4 h-4" />
                          Smallest Feasible Intervention
                        </span>
                        <span className="px-2.5 py-0.5 rounded-full bg-white text-xs font-mono font-bold text-[#14171D]">
                          {fmt(optimizationResult.recommended.total_cost)}{' '}
                          {optimizationResult.cost_unit_label}
                        </span>
                      </div>

                      {/* Recommended Action Setpoints */}
                      <div className="space-y-1.5">
                        {optimizationResult.recommended.actions.map((act) => (
                          <div
                            key={act.variable}
                            className="rounded-xl bg-white px-3 py-2.5 flex items-center justify-between gap-2 shadow-xs"
                          >
                            <div>
                              <div className="text-xs font-bold text-[#14171D]">
                                {act.variable}
                              </div>
                              <div className="text-[11px] font-mono text-[#6B7280] flex items-center gap-1 mt-0.5">
                                <span>{fmt(act.baseline)}</span>
                                <ArrowRight className="w-3 h-3 text-[#14171D]" />
                                <span className="text-[#14171D] font-bold">
                                  {fmt(act.recommended_value)}
                                  {act.unit ? ` ${act.unit}` : ''}
                                </span>
                              </div>
                            </div>
                            <div className="text-right font-mono">
                              <div className="text-[11px] font-bold text-[#14171D]">
                                {act.delta > 0 ? '+' : ''}
                                {fmt(act.delta)}
                              </div>
                              <div className="text-[10px] text-[#6B7280]">
                                {fmt(act.variable_cost)} {optimizationResult.cost_unit_label}
                              </div>
                            </div>
                          </div>
                        ))}
                      </div>

                      {/* Outcome Prediction + 95% CI */}
                      <div className="flex items-center justify-between text-[11px] font-mono bg-white/85 rounded-xl px-3 py-2">
                        <span className="text-[#6B7280]">{outcome}</span>
                        <span className="text-[#14171D]">
                          {fmt(optimizationResult.baseline_outcome)} →{' '}
                          <strong className="text-emerald-700">
                            {fmt(optimizationResult.recommended.predicted_outcome)}
                          </strong>
                          <span className="text-[#6B7280] ml-1.5">
                            (CI [{fmt(optimizationResult.recommended.confidence_interval_95?.[0])},{' '}
                            {fmt(optimizationResult.recommended.confidence_interval_95?.[1])}])
                          </span>
                        </span>
                      </div>

                      <p className="text-[11px] leading-relaxed text-[#423107]">
                        {optimizationResult.explanation}
                      </p>

                      <button
                        type="button"
                        onClick={() =>
                          onApplyRecommendationToGraph(optimizationResult.recommended)
                        }
                        className="w-full py-2 px-3 rounded-full bg-[#14171D] hover:bg-[#262B35] text-white text-xs font-semibold transition-colors flex items-center justify-center gap-1.5"
                      >
                        <span>Visualize Propagation on Causal Graph</span>
                        <ArrowUpRight className="w-3.5 h-3.5" />
                      </button>
                    </div>

                    {/* Ranked Alternatives (Soft Sage Pills) */}
                    {optimizationResult.alternatives?.length > 0 && (
                      <div className="rounded-2xl bg-[#F4F5F7] border border-[#E5E7EB] p-3.5 space-y-2">
                        <span className="text-[11px] font-bold text-[#14171D]">
                          Evaluated Feasible Alternatives
                        </span>
                        <div className="space-y-1.5">
                          {optimizationResult.alternatives.slice(0, 3).map((alt) => (
                            <div
                              key={alt.rank}
                              className="rounded-xl bg-[#D5E5E2] px-3 py-2 flex items-center justify-between gap-2 text-[11px]"
                            >
                              <div className="min-w-0">
                                <div className="font-semibold text-[#14171D] truncate">
                                  #{alt.rank} {alt.actions.map((a) => a.variable).join(' + ')}
                                </div>
                                <div className="font-mono text-[10px] text-[#28423D]">
                                  {outcome} → {fmt(alt.predicted_outcome)}
                                </div>
                              </div>
                              <div className="flex items-center gap-2 shrink-0">
                                <span className="font-mono font-semibold text-[#14171D]">
                                  {fmt(alt.total_cost)} {optimizationResult.cost_unit_label}
                                </span>
                                <button
                                  type="button"
                                  onClick={() => onApplyRecommendationToGraph(alt)}
                                  title="Inspect on Causal Graph"
                                  className="w-6 h-6 rounded-full bg-white hover:bg-[#14171D] text-[#14171D] hover:text-white flex items-center justify-center transition-colors"
                                >
                                  <ArrowUpRight className="w-3.5 h-3.5" />
                                </button>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Assumptions & Uncertainty Disclosure */}
                    {optimizationResult.assumptions?.length > 0 && (
                      <div className="rounded-2xl bg-[#F4F5F7] border border-[#E5E7EB] p-3.5 space-y-1">
                        <span className="text-[10px] font-mono uppercase tracking-wider text-[#6B7280]">
                          Optimization Assumptions & Uncertainty
                        </span>
                        {optimizationResult.assumptions.map((a, idx) => (
                          <p key={idx} className="text-[11px] text-[#4B5563] leading-snug">
                            • {a}
                          </p>
                        ))}
                      </div>
                    )}
                  </>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
