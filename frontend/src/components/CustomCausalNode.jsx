import React, { memo } from 'react';
import { Handle, Position } from 'reactflow';

function formatVal(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
  const n = Number(val);
  if (Math.abs(n) >= 1000) return n.toFixed(0);
  if (Math.abs(n) >= 10) return n.toFixed(1);
  return n.toFixed(2);
}

function CustomCausalNode({ data, selected }) {
  const {
    label,
    role, // 'root_cause' | 'outcome' | 'mediator' | 'non_causal'
    baselineVal,
    simEffect, // { post_intervention, delta, status } | null
    totalStdEffect,
    isSimulationActive,
  } = data;

  const isIntervened = simEffect?.status === 'intervened';
  const isDownstream =
    simEffect?.status === 'downstream_affected' && Math.abs(simEffect.delta) > 1e-5;
  const isOutcome = role === 'outcome';
  const isRootCause = role === 'root_cause';
  const isMuted = isSimulationActive && !isIntervened && !isDownstream && !isOutcome;

  let cardClass = 'bg-[#FFFFFF] border-[#E5E7EB]';
  let badge = null;

  if (isIntervened) {
    cardClass = 'bg-[#D8CEF4] border-[#14171D] ring-2 ring-[#14171D]/15';
    badge = { text: 'do(X)', cls: 'bg-[#14171D] text-white' };
  } else if (isOutcome) {
    cardClass = 'bg-[#FAD4EC] border-[#F0B8DC]';
    badge = { text: 'OUTCOME', cls: 'bg-white text-[#14171D]' };
  } else if (isRootCause) {
    cardClass = 'bg-[#FEE5A5] border-[#F4CE74]';
    badge = { text: 'ROOT CAUSE', cls: 'bg-white text-[#14171D]' };
  } else if (isDownstream) {
    cardClass = 'bg-[#D5E5E2] border-[#B6D1CC]';
    badge = { text: 'AFFECTED', cls: 'bg-white text-[#14171D]' };
  }

  if (selected) {
    cardClass = `${cardClass} ring-2 ring-[#14171D]`;
  }

  const delta = simEffect?.delta;
  const showDelta =
    isSimulationActive && simEffect && (isIntervened || isDownstream || isOutcome);

  return (
    <div
      className={`relative w-[204px] rounded-2xl border transition-all duration-150 shadow-[0_6px_18px_rgba(20,23,29,0.06)] ${cardClass} ${
        isMuted ? 'opacity-45' : 'opacity-100'
      }`}
    >
      <Handle
        type="target"
        position={Position.Left}
        className="!w-2.5 !h-2.5 !bg-white !border-2 !border-[#14171D]"
      />

      <div className="px-3.5 py-3">
        <div className="flex items-center justify-between gap-1.5 mb-1.5">
          <span className="text-xs font-bold text-[#14171D] truncate" title={label}>
            {label}
          </span>
          {badge && (
            <span
              className={`text-[9px] font-mono font-semibold uppercase tracking-wider px-2 py-0.5 rounded-full shrink-0 shadow-xs ${badge.cls}`}
            >
              {badge.text}
            </span>
          )}
        </div>

        {/* Baseline & live post-intervention values */}
        <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
          {showDelta ? (
            <>
              <span className="text-[#4B5563]">
                {formatVal(baselineVal)} →{' '}
                <span className="text-[#14171D] font-bold">
                  {formatVal(simEffect.post_intervention)}
                </span>
              </span>
              <span
                className={`text-[10px] font-semibold px-1.5 py-0.5 rounded-full bg-white/85 ${
                  Math.abs(delta) < 1e-5
                    ? 'text-[#6B7280]'
                    : delta < 0
                      ? 'text-emerald-700'
                      : 'text-rose-700'
                }`}
              >
                {delta > 0 ? '+' : ''}
                {formatVal(delta)}
              </span>
            </>
          ) : (
            <>
              <span className="text-[#4B5563]">
                val <span className="text-[#14171D] font-semibold">{formatVal(baselineVal)}</span>
              </span>
              {!isOutcome && totalStdEffect !== undefined && (
                <span
                  className="text-[10px] px-1.5 py-0.5 rounded-full bg-white/75 text-[#14171D] font-medium"
                  title="Total standardized causal effect on outcome"
                >
                  {totalStdEffect >= 0 ? '+' : ''}
                  {Number(totalStdEffect).toFixed(2)}σ
                </span>
              )}
            </>
          )}
        </div>
      </div>

      <Handle
        type="source"
        position={Position.Right}
        className="!w-2.5 !h-2.5 !bg-white !border-2 !border-[#14171D]"
      />
    </div>
  );
}

export default memo(CustomCausalNode);
