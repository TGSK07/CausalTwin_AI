import React from 'react';
import { Activity, CheckCircle2, GitBranch, Layers, Sliders, Target } from 'lucide-react';

const STEPS = [
  { id: 1, label: 'Data & Roles', icon: Layers },
  { id: 2, label: 'Causal Graph', icon: GitBranch },
  { id: 3, label: 'Simulate do(X)', icon: Sliders },
  { id: 4, label: 'Min-Cost Action', icon: Target },
];

export default function Header({ currentStep, backendStatus, busyAction, datasetName }) {
  const busyLabel =
    busyAction === 'loading_data'
      ? 'Profiling dataset...'
      : busyAction === 'discovering'
        ? 'Discovering causal graph...'
        : busyAction === 'simulating'
          ? 'Propagating do(X)...'
          : busyAction === 'optimizing'
            ? 'Optimizing min-cost action...'
            : null;

  return (
    <header className="h-16 shrink-0 bg-[#FFFFFF] border-b border-[#E5E7EB] px-5 flex items-center justify-between gap-4">
      {/* Brand with signature bold dark circular emblem */}
      <div className="flex items-center gap-3 min-w-0">
        <div className="w-9 h-9 rounded-full bg-[#14171D] flex items-center justify-center shrink-0 shadow-sm">
          <GitBranch className="w-4 h-4 text-white" />
        </div>
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className="text-base font-bold tracking-tight text-[#14171D]">
              CausalTwin
            </span>
            <span className="text-[10px] font-mono font-medium uppercase tracking-wider px-2 py-0.5 rounded-full bg-[#F4F5F7] border border-[#E5E7EB] text-[#6B7280]">
              SNH-AI-01
            </span>
          </div>
          <p className="text-[11px] text-[#6B7280] truncate">
            {datasetName || 'Causal Decision Intelligence System'}
          </p>
        </div>
      </div>

      {/* Soft Pill 4-Step Workflow Stepper */}
      <nav
        aria-label="Workflow steps"
        className="hidden lg:flex items-center gap-1 bg-[#F4F5F7] rounded-full p-1 border border-[#E5E7EB]"
      >
        {STEPS.map((step) => {
          const Icon = step.icon;
          const isCompleted = currentStep > step.id;
          const isActive = currentStep === step.id;
          return (
            <div
              key={step.id}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium transition-all ${
                isActive
                  ? 'bg-[#14171D] text-white shadow-sm'
                  : isCompleted
                    ? 'bg-[#D5E5E2] text-[#14171D]'
                    : 'text-[#6B7280]'
              }`}
            >
              {isCompleted ? (
                <CheckCircle2 className="w-3.5 h-3.5 text-[#14171D]" />
              ) : (
                <Icon className="w-3.5 h-3.5" />
              )}
              <span>{step.label}</span>
            </div>
          );
        })}
      </nav>

      {/* Live Analysis / Engine Status Pill */}
      <div className="flex items-center gap-3 shrink-0">
        {busyLabel ? (
          <div className="flex items-center gap-2 text-xs text-[#14171D] bg-[#D8CEF4] px-3.5 py-1.5 rounded-full font-medium">
            <Activity className="w-3.5 h-3.5 animate-pulse" />
            <span>{busyLabel}</span>
          </div>
        ) : (
          <div className="flex items-center gap-2 text-xs text-[#14171D] bg-[#F4F5F7] border border-[#E5E7EB] px-3.5 py-1.5 rounded-full">
            <span
              className={`w-2 h-2 rounded-full ${
                backendStatus === 'online'
                  ? 'bg-emerald-500'
                  : backendStatus === 'offline'
                    ? 'bg-rose-500'
                    : 'bg-amber-400'
              }`}
            />
            <span className="font-mono text-[11px] font-medium">
              {backendStatus === 'online'
                ? 'API Ready'
                : backendStatus === 'offline'
                  ? 'API Offline'
                  : 'Connecting'}
            </span>
          </div>
        )}
      </div>
    </header>
  );
}
