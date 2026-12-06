import React, { useRef } from 'react';
import {
  AlertTriangle,
  ArrowUpRight,
  Check,
  Database,
  Info,
  Play,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';

export default function DataSystemPanel({
  profile,
  busyAction,
  selectedOutcome,
  setSelectedOutcome,
  outcomeGoal,
  setOutcomeGoal,
  selectedVariables,
  setSelectedVariables,
  timestampCol,
  setTimestampCol,
  outcomeBannerDismissed,
  setOutcomeBannerDismissed,
  method,
  setMethod,
  alpha,
  setAlpha,
  outcomeAsSink,
  setOutcomeAsSink,
  modelType,
  setModelType,
  baselineMode,
  setBaselineMode,
  discoveryResult,
  onLoadSynthetic,
  onUploadFile,
  onRunDiscovery,
}) {
  const fileInputRef = useRef(null);
  const isBusy = Boolean(busyAction);

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadFile(file);
      e.target.value = '';
    }
  };

  const toggleVariable = (varName) => {
    if (varName === selectedOutcome) return;
    if (selectedVariables.includes(varName)) {
      if (selectedVariables.length <= 2) return;
      setSelectedVariables(selectedVariables.filter((v) => v !== varName));
    } else {
      setSelectedVariables([...selectedVariables, varName]);
    }
  };

  const handleOutcomeChange = (nextOutcome) => {
    setSelectedOutcome(nextOutcome);
    if (nextOutcome && !selectedVariables.includes(nextOutcome)) {
      setSelectedVariables([...selectedVariables, nextOutcome]);
    }
  };

  const allNonTimestampVars = (profile?.variables || []).filter(
    (v) => v.inferred_type !== 'datetime' && v.semantic_role !== 'timestamp'
  );
  const usableVariables = profile?.usable_variables || [];
  const variableMetaMap = {};
  (profile?.variables || []).forEach((v) => {
    variableMetaMap[v.name] = v;
  });
  const sanitizerNotes = profile?.sanitizer_report?.summary_notes || [];

  return (
    <aside className="w-full lg:w-[308px] xl:w-[328px] shrink-0 bg-[#FFFFFF] border-b lg:border-b-0 lg:border-r border-[#E5E7EB] flex flex-col overflow-y-auto">
      <div className="p-4 space-y-4">
        {/* Section Heading */}
        <div className="flex items-center justify-between">
          <div>
            <span className="text-[10px] font-mono uppercase tracking-wider text-[#6B7280]">
              A · Data & System
            </span>
            <h2 className="text-sm font-bold text-[#14171D]">
              Dataset & Causal Setup
            </h2>
          </div>
          {profile?.is_synthetic_demo && (
            <span className="text-[10px] font-semibold px-2.5 py-0.5 rounded-full bg-[#FEE5A5] text-[#14171D]">
              DEMO
            </span>
          )}
        </div>

        {/* Step 1: Data Source Bento Buttons */}
        <div className="grid grid-cols-1 gap-2">
          <button
            type="button"
            disabled={isBusy}
            onClick={onLoadSynthetic}
            className="group w-full flex items-center justify-between px-3.5 py-2.5 rounded-2xl bg-[#D5E5E2] hover:bg-[#C6DBD7] text-[#14171D] text-xs font-semibold transition-colors disabled:opacity-50"
          >
            <span className="flex items-center gap-2">
              <Sparkles className="w-3.5 h-3.5" />
              <span>Load Manufacturing Demo</span>
            </span>
            <span className="w-6 h-6 rounded-full bg-white flex items-center justify-center shadow-xs">
              <ArrowUpRight className="w-3.5 h-3.5 text-[#14171D]" />
            </span>
          </button>

          <button
            type="button"
            disabled={isBusy}
            onClick={() => fileInputRef.current?.click()}
            className="w-full flex items-center justify-between px-3.5 py-2.5 rounded-2xl bg-[#F4F5F7] hover:bg-[#EAECEF] border border-[#E5E7EB] text-[#14171D] text-xs font-medium transition-colors disabled:opacity-50"
          >
            <span className="flex items-center gap-2">
              <Upload className="w-3.5 h-3.5 text-[#6B7280]" />
              <span>Upload CSV / Excel</span>
            </span>
            <span className="text-[10px] font-mono text-[#6B7280]">.csv .xlsx</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,.tsv,.xlsx"
            onChange={handleFileChange}
            className="hidden"
          />
        </div>

        {/* Compact Dataset Summary Card */}
        {profile && (
          <div className="rounded-2xl bg-[#F4F5F7] border border-[#E5E7EB] p-3.5 space-y-2.5">
            <div className="flex items-start gap-2.5">
              <div className="w-7 h-7 rounded-full bg-white border border-[#E5E7EB] flex items-center justify-center shrink-0">
                <Database className="w-3.5 h-3.5 text-[#14171D]" />
              </div>
              <div className="min-w-0">
                <p className="text-xs font-semibold text-[#14171D] truncate">
                  {profile.dataset_name}
                </p>
                <p className="text-[11px] font-mono text-[#6B7280] mt-0.5">
                  {profile.n_rows.toLocaleString()} rows · {profile.n_columns} cols ·{' '}
                  {profile.missing_cell_pct}% missing
                </p>
              </div>
            </div>

            {/* Dismissible Semantic Outcome Auto-Selection Info Banner */}
            {!outcomeBannerDismissed && profile.outcome_reasoning && (
              <div className="flex items-start justify-between gap-2 p-2.5 rounded-xl bg-[#D8CEF4]/70 text-[11px] text-[#14171D]">
                <div className="flex items-start gap-2 min-w-0">
                  <Info className="w-3.5 h-3.5 shrink-0 mt-0.5 text-[#372863]" />
                  <span className="leading-snug">
                    <strong>Auto-selected {profile.suggested_outcome}:</strong>{' '}
                    {profile.outcome_reasoning}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setOutcomeBannerDismissed(true)}
                  aria-label="Dismiss outcome selection info"
                  className="text-[#372863] hover:text-[#14171D] shrink-0"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}

            {/* Sanitizer Cleanup Notes */}
            {sanitizerNotes.length > 0 && (
              <div className="space-y-1 pt-2 border-t border-[#E5E7EB]">
                <span className="text-[10px] font-mono uppercase tracking-wider text-[#6B7280]">
                  Auto-Sanitized
                </span>
                {sanitizerNotes.slice(0, 3).map((note, i) => (
                  <p key={i} className="text-[11px] leading-snug text-[#4B5563]">
                    ✓ {note}
                  </p>
                ))}
              </div>
            )}

            {profile.warnings?.length > 0 && (
              <div className="space-y-1 pt-2 border-t border-[#E5E7EB]">
                {profile.warnings.slice(0, 2).map((w, i) => (
                  <p key={i} className="text-[11px] leading-relaxed text-[#6B7280]">
                    • {w}
                  </p>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Outcome & Variable Selection */}
        {profile && (
          <div className="space-y-3.5">
            <div>
              <label className="block text-[11px] font-semibold text-[#6B7280] mb-1">
                Outcome Variable (Y)
              </label>
              <select
                value={selectedOutcome}
                onChange={(e) => handleOutcomeChange(e.target.value)}
                disabled={isBusy}
                className="w-full rounded-xl bg-[#F4F5F7] border border-[#E5E7EB] px-3 py-2 text-xs font-medium text-[#14171D] focus:outline-none focus:border-[#14171D]"
              >
                {usableVariables.map((v) => (
                  <option key={v} value={v}>
                    {v}
                  </option>
                ))}
              </select>
            </div>

            {/* Optimization Direction */}
            <div>
              <label className="block text-[11px] font-semibold text-[#6B7280] mb-1">
                Outcome Goal
              </label>
              <div className="grid grid-cols-2 gap-1.5 bg-[#F4F5F7] p-1 rounded-full border border-[#E5E7EB]">
                {[
                  { value: 'minimize', label: 'Minimize (Risk)' },
                  { value: 'maximize', label: 'Maximize (Yield)' },
                ].map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setOutcomeGoal(opt.value)}
                    className={`px-2.5 py-1.5 rounded-full text-[11px] font-semibold transition-all ${
                      outcomeGoal === opt.value
                        ? 'bg-[#14171D] text-white shadow-sm'
                        : 'text-[#6B7280] hover:text-[#14171D]'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Optional Timestamp */}
            {profile.potential_timestamps?.length > 0 && (
              <div>
                <label className="block text-[11px] font-semibold text-[#6B7280] mb-1">
                  Timestamp Column
                </label>
                <select
                  value={timestampCol}
                  onChange={(e) => setTimestampCol(e.target.value)}
                  className="w-full rounded-xl bg-[#F4F5F7] border border-[#E5E7EB] px-3 py-2 text-xs text-[#14171D] focus:outline-none focus:border-[#14171D]"
                >
                  <option value="">None (Cross-sectional)</option>
                  {profile.potential_timestamps.map((ts) => (
                    <option key={ts} value={ts}>
                      {ts}
                    </option>
                  ))}
                </select>
              </div>
            )}

            {/* Variable Selection Chips with Semantic Tooltips & Auto-Excluded Badges */}
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <label className="text-[11px] font-semibold text-[#6B7280]">
                  Candidate Variables ({selectedVariables.length}/{allNonTimestampVars.length})
                </label>
              </div>
              <div className="flex flex-wrap gap-1.5 max-h-40 overflow-y-auto pr-1">
                {allNonTimestampVars.map((meta) => {
                  const varName = meta.name;
                  const isSelected = selectedVariables.includes(varName);
                  const isOutcome = varName === selectedOutcome;
                  const isHardExcluded =
                    meta.auto_excluded && meta.excluded_category !== 'collinear';
                  const warnBadge =
                    meta.excluded_category === 'high_missing'
                      ? `${Math.round(meta.missing_pct)}% NA`
                      : meta.excluded_category === 'collinear'
                        ? 'collinear'
                        : meta.excluded_category === 'identifier'
                          ? 'ID'
                          : meta.excluded_category === 'zero_variance'
                            ? 'const'
                            : meta.semantic_role === 'exogenous_context'
                              ? 'exo'
                              : null;
                  const tooltip = [
                    meta.reasoning || `Type: ${meta.inferred_type || 'numeric'}`,
                    meta.excluded_reason ? `Excluded: ${meta.excluded_reason}` : null,
                  ]
                    .filter(Boolean)
                    .join(' · ');

                  return (
                    <button
                      key={varName}
                      type="button"
                      disabled={isHardExcluded}
                      onClick={() => toggleVariable(varName)}
                      title={tooltip}
                      className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-medium border transition-colors ${
                        isOutcome
                          ? 'bg-[#FAD4EC] border-[#F0B8DC] text-[#14171D] cursor-default'
                          : isHardExcluded
                            ? 'bg-[#F4F5F7] border-dashed border-[#D1D5DB] text-[#9CA3AF] cursor-not-allowed'
                            : isSelected
                              ? 'bg-[#FFFFFF] border-[#D1D5DB] text-[#14171D] hover:border-[#14171D]'
                              : 'bg-[#F4F5F7] border-transparent text-[#9CA3AF] hover:text-[#6B7280]'
                      }`}
                    >
                      {isSelected && <Check className="w-3 h-3 text-[#14171D]" />}
                      <span>{varName}</span>
                      {warnBadge && (
                        <span
                          className={`text-[9px] font-mono px-1.5 py-0.2 rounded-full ${
                            meta.auto_excluded
                              ? 'bg-[#FEE5A5] text-[#423107]'
                              : 'bg-[#E5E7EB] text-[#4B5563]'
                          }`}
                        >
                          {warnBadge}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Discovery & SCM Configuration */}
            <div className="pt-3 border-t border-[#E5E7EB] space-y-3">
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[11px] font-semibold text-[#6B7280] mb-1">
                    Discovery Method
                  </label>
                  <select
                    value={method}
                    onChange={(e) => setMethod(e.target.value)}
                    className="w-full rounded-xl bg-[#F4F5F7] border border-[#E5E7EB] px-2.5 py-1.5 text-[11px] font-medium text-[#14171D] focus:outline-none focus:border-[#14171D]"
                  >
                    <option value="direct_lingam">DirectLiNGAM</option>
                    <option value="pc">PC (Fisher-Z)</option>
                    <option value="bic_score">BIC Score DAG</option>
                  </select>
                </div>

                <div>
                  <label className="block text-[11px] font-semibold text-[#6B7280] mb-1">
                    SCM Equations
                  </label>
                  <select
                    value={modelType}
                    onChange={(e) => setModelType(e.target.value)}
                    className="w-full rounded-xl bg-[#F4F5F7] border border-[#E5E7EB] px-2.5 py-1.5 text-[11px] font-medium text-[#14171D] focus:outline-none focus:border-[#14171D]"
                  >
                    <option value="linear">Linear Ridge</option>
                    <option value="nonlinear">Nonlinear Poly</option>
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[11px] font-semibold text-[#6B7280] mb-1">
                    Alpha (p-cut)
                  </label>
                  <select
                    value={alpha}
                    onChange={(e) => setAlpha(Number(e.target.value))}
                    className="w-full rounded-xl bg-[#F4F5F7] border border-[#E5E7EB] px-2.5 py-1.5 text-[11px] font-mono text-[#14171D] focus:outline-none focus:border-[#14171D]"
                  >
                    <option value={0.01}>0.01 (Strict)</option>
                    <option value={0.05}>0.05 (Standard)</option>
                    <option value={0.1}>0.10 (Exploratory)</option>
                  </select>
                </div>

                <div>
                  <label className="block text-[11px] font-semibold text-[#6B7280] mb-1">
                    Baseline State
                  </label>
                  <select
                    value={baselineMode}
                    onChange={(e) => setBaselineMode(e.target.value)}
                    className="w-full rounded-xl bg-[#F4F5F7] border border-[#E5E7EB] px-2.5 py-1.5 text-[11px] font-medium text-[#14171D] focus:outline-none focus:border-[#14171D]"
                  >
                    <option value="auto">Abnormal / High-Risk</option>
                    <option value="mean">Dataset Mean</option>
                  </select>
                </div>
              </div>

              <label className="flex items-start gap-2 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={outcomeAsSink}
                  onChange={(e) => setOutcomeAsSink(e.target.checked)}
                  className="mt-0.5 rounded border-[#D1D5DB] text-[#14171D] accent-[#14171D]"
                />
                <span className="text-[11px] text-[#6B7280] leading-snug">
                  Constrain outcome as terminal sink{' '}
                  <span className="text-[#14171D] font-medium">(domain assumption)</span>
                </span>
              </label>

              <button
                type="button"
                disabled={isBusy || !profile.causal_ready || !selectedOutcome}
                onClick={() => onRunDiscovery()}
                className="w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-full bg-[#14171D] hover:bg-[#262B35] text-white text-xs font-semibold transition-colors shadow-sm disabled:opacity-40"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>{discoveryResult ? 'Re-Run Causal Discovery' : 'Discover Root Causes'}</span>
              </button>
            </div>
          </div>
        )}

        {/* Active Baseline Snapshot (Pastel Blush Card) */}
        {discoveryResult?.baseline_info && (
          <div className="rounded-2xl bg-[#FAD4EC] p-3.5 space-y-1">
            <span className="text-[10px] font-mono uppercase tracking-wider text-[#5B2145]">
              Active Operating State
            </span>
            <p className="text-xs font-semibold text-[#14171D]">
              {discoveryResult.baseline_info.label}
            </p>
            <div className="flex items-center justify-between pt-1">
              <span className="text-[11px] text-[#5B2145]">
                Baseline {discoveryResult.graph.outcome}
              </span>
              <span className="px-2.5 py-0.5 rounded-full bg-white font-mono text-xs font-bold text-[#14171D]">
                {Number(discoveryResult.baseline[discoveryResult.graph.outcome]).toFixed(2)}
              </span>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
