import React, { useMemo, useState } from 'react';
import ReactFlow, {
  Background,
  Controls,
  MarkerType,
  MiniMap,
} from 'reactflow';
import {
  AlertCircle,
  Eye,
  GitBranch,
  Info,
  Plus,
  ShieldAlert,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react';
import CustomCausalNode from './CustomCausalNode';

const nodeTypes = {
  causalNode: CustomCausalNode,
};

function computeLayeredPositions(nodes) {
  const byLayer = new Map();
  nodes.forEach((n) => {
    const l = n.layer ?? 0;
    if (!byLayer.has(l)) byLayer.set(l, []);
    byLayer.get(l).push(n);
  });

  const sortedLayers = Array.from(byLayer.keys()).sort((a, b) => a - b);
  const maxPerLayer = Math.max(1, ...sortedLayers.map((l) => byLayer.get(l).length));
  const verticalGap = 118;
  const horizontalGap = 266;
  const totalHeight = Math.max(380, maxPerLayer * verticalGap);

  const positions = {};
  sortedLayers.forEach((layer, colIdx) => {
    const group = byLayer
      .get(layer)
      .slice()
      .sort((a, b) => Math.abs(b.total_standardized_effect) - Math.abs(a.total_standardized_effect));
    const groupHeight = (group.length - 1) * verticalGap;
    const startY = (totalHeight - groupHeight) / 2;

    group.forEach((node, rowIdx) => {
      positions[node.id] = {
        x: 40 + colIdx * horizontalGap,
        y: Math.round(startY + rowIdx * verticalGap),
      };
    });
  });

  return positions;
}

export default function CausalGraphPanel({
  profile,
  discoveryResult,
  simulationResult,
  showGroundTruth,
  setShowGroundTruth,
  selectedElement,
  setSelectedElement,
  onSelectVariableForSim,
  onLoadSynthetic,
  onAddDomainEdge,
  onRemoveEdge,
}) {
  const [showAssumptions, setShowAssumptions] = useState(false);
  const [showAddEdge, setShowAddEdge] = useState(false);
  const [newEdgeSource, setNewEdgeSource] = useState('');
  const [newEdgeTarget, setNewEdgeTarget] = useState('');

  const graph = discoveryResult?.graph || null;
  const baseline = discoveryResult?.baseline || {};
  const gtComparison = graph?.ground_truth_comparison || null;

  const simEffectsMap = useMemo(() => {
    const map = {};
    if (simulationResult?.variable_effects) {
      simulationResult.variable_effects.forEach((ve) => {
        map[ve.variable] = ve;
      });
    }
    return map;
  }, [simulationResult]);

  const { flowNodes, flowEdges } = useMemo(() => {
    if (!graph?.nodes?.length) return { flowNodes: [], flowEdges: [] };

    const positions = computeLayeredPositions(graph.nodes);
    const isSimActive = Boolean(simulationResult);
    const intervenedSet = new Set(Object.keys(simulationResult?.interventions || {}));
    const activeNodesSet = new Set(
      (simulationResult?.variable_effects || [])
        .filter(
          (ve) =>
            ve.status === 'intervened' ||
            (ve.status === 'downstream_affected' && Math.abs(ve.delta) > 1e-5) ||
            (ve.status === 'outcome' && Math.abs(ve.delta) > 1e-5)
        )
        .map((ve) => ve.variable)
    );

    const nodes = graph.nodes.map((n) => ({
      id: n.id,
      type: 'causalNode',
      position: positions[n.id] || { x: 40, y: 40 },
      data: {
        ...n,
        baselineVal: baseline[n.id],
        simEffect: simEffectsMap[n.id] || null,
        totalStdEffect: n.total_standardized_effect,
        isSimulationActive: isSimActive,
      },
    }));

    const edges = graph.edges.map((e) => {
      const isDomain = e.origin === 'domain_assumption';
      const isSevered = isSimActive && intervenedSet.has(e.target);
      const isActivePath =
        isSimActive &&
        !isSevered &&
        activeNodesSet.has(e.source) &&
        activeNodesSet.has(e.target);

      let stroke = e.standardized_weight < 0 ? '#9D174D' : '#14171D';
      let opacity = 0.78;
      let strokeDasharray = isDomain || e.orientation_uncertain ? '6 4' : undefined;

      if (isSevered) {
        stroke = '#9CA3AF';
        opacity = 0.3;
        strokeDasharray = '4 4';
      } else if (isSimActive && !isActivePath) {
        stroke = '#9CA3AF';
        opacity = 0.3;
      } else if (isActivePath) {
        stroke = e.standardized_weight < 0 ? '#9D174D' : '#14171D';
        opacity = 1;
      }

      const width = Math.min(3.2, Math.max(1.4, 1.3 + Math.abs(e.standardized_weight) * 1.8));
      const sign = e.standardized_weight >= 0 ? '+' : '';
      const labelText = isSevered
        ? 'severed'
        : `${sign}${Number(e.standardized_weight).toFixed(2)}${isDomain ? ' (dom)' : ''}`;

      return {
        id: e.id,
        source: e.source,
        target: e.target,
        type: 'smoothstep',
        animated: isActivePath,
        label: labelText,
        labelStyle: {
          fill: isSevered ? '#9CA3AF' : '#14171D',
          fontSize: 10,
          fontFamily: 'JetBrains Mono, monospace',
          fontWeight: 600,
        },
        labelBgStyle: {
          fill: '#FFFFFF',
          fillOpacity: 0.96,
          stroke: '#E5E7EB',
          strokeWidth: 1,
        },
        labelBgPadding: [5, 2],
        labelBgBorderRadius: 999,
        style: {
          stroke,
          strokeWidth: isActivePath ? width + 0.6 : width,
          opacity,
          strokeDasharray,
        },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: stroke,
          width: 15,
          height: 15,
        },
        data: e,
      };
    });

    // Optional post-hoc ground truth overlay (missed true edges only, clearly tagged)
    if (showGroundTruth && gtComparison?.ground_truth_edges) {
      const existing = new Set(graph.edges.map((e) => `${e.source}->${e.target}`));
      gtComparison.ground_truth_edges.forEach((gt) => {
        const key = `${gt.source}->${gt.target}`;
        if (!existing.has(key)) {
          edges.push({
            id: `gt-missed-${key}`,
            source: gt.source,
            target: gt.target,
            type: 'smoothstep',
            label: 'GT missed',
            labelStyle: {
              fill: '#92400E',
              fontSize: 9,
              fontFamily: 'JetBrains Mono, monospace',
              fontWeight: 600,
            },
            labelBgStyle: { fill: '#FEE5A5', fillOpacity: 0.95 },
            labelBgPadding: [5, 2],
            labelBgBorderRadius: 999,
            style: {
              stroke: '#D97706',
              strokeWidth: 1.6,
              strokeDasharray: '3 4',
              opacity: 0.75,
            },
            markerEnd: {
              type: MarkerType.ArrowClosed,
              color: '#D97706',
              width: 14,
              height: 14,
            },
            data: {
              id: `gt-missed-${key}`,
              source: gt.source,
              target: gt.target,
              origin: 'ground_truth_missed',
              mechanism: gt.mechanism,
            },
          });
        }
      });
    }

    return { flowNodes: nodes, flowEdges: edges };
  }, [graph, baseline, simEffectsMap, simulationResult, showGroundTruth, gtComparison]);

  const handleSubmitDomainEdge = async (e) => {
    e.preventDefault();
    if (!newEdgeSource || !newEdgeTarget || newEdgeSource === newEdgeTarget) return;
    await onAddDomainEdge(newEdgeSource, newEdgeTarget);
    setNewEdgeSource('');
    setNewEdgeTarget('');
    setShowAddEdge(false);
  };

  // Empty state before data & discovery
  if (!graph) {
    return (
      <section className="flex-1 bg-[#F4F5F7] flex flex-col items-center justify-center p-8 text-center min-h-[420px]">
        <div className="max-w-md bg-white rounded-3xl border border-[#E5E7EB] p-8 shadow-[0_8px_30px_rgba(20,23,29,0.05)] space-y-5">
          <div className="w-12 h-12 mx-auto rounded-full bg-[#D5E5E2] flex items-center justify-center">
            <GitBranch className="w-6 h-6 text-[#14171D]" />
          </div>
          <div className="space-y-1.5">
            <p className="text-[11px] font-mono uppercase tracking-wider text-[#6B7280]">
              B · Interactive Causal Graph
            </p>
            <h2 className="text-lg font-bold text-[#14171D]">
              {profile
                ? 'Confirm variables and discover causal structure'
                : 'Start with the synthetic line or upload your dataset'}
            </h2>
            <p className="text-xs leading-relaxed text-[#6B7280]">
              {profile
                ? 'Verify your outcome variable and candidate features in the left panel, then click "Discover Root Causes" to estimate a directed causal graph and Structural Causal Model.'
                : 'CausalTwin discovers candidate cause-and-effect structure, simulates do(X = x) interventions, and computes the lowest-cost feasible action to reduce failure risk.'}
            </p>
          </div>
          {!profile && (
            <button
              type="button"
              onClick={onLoadSynthetic}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full bg-[#14171D] hover:bg-[#262B35] text-white text-xs font-semibold transition-colors shadow-sm"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>Run Manufacturing Demo</span>
            </button>
          )}
        </div>
      </section>
    );
  }

  return (
    <section className="flex-1 bg-[#F4F5F7] flex flex-col min-w-0 min-h-[520px] relative">
      {/* Top Graph Toolbar */}
      <div className="px-4 py-2.5 bg-[#FFFFFF] border-b border-[#E5E7EB] flex flex-wrap items-center justify-between gap-2 z-10">
        <div className="flex items-center gap-3 flex-wrap min-w-0">
          <span className="text-[11px] font-mono uppercase tracking-wider text-[#6B7280]">
            B · Causal Graph
          </span>
          <span className="text-xs text-[#D1D5DB]">|</span>
          <div className="flex items-center gap-1.5 flex-wrap">
            <span className="text-[11px] font-medium text-[#6B7280]">Root Causes:</span>
            {graph.root_causes?.length > 0 ? (
              graph.root_causes.map((rc) => (
                <button
                  key={rc.variable}
                  type="button"
                  onClick={() => onSelectVariableForSim(rc.variable)}
                  title="Click to simulate intervention on this root cause"
                  className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-[#FEE5A5] hover:bg-[#FBD980] text-[11px] font-semibold text-[#14171D] transition-colors"
                >
                  <span>{rc.variable}</span>
                  <span className="font-mono text-[10px] bg-white/80 px-1.5 rounded-full">
                    {rc.total_standardized_effect >= 0 ? '+' : ''}
                    {rc.total_standardized_effect.toFixed(2)}σ
                  </span>
                </button>
              ))
            ) : (
              <span className="text-[11px] text-[#6B7280] italic">None identified</span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-1.5">
          {/* Add Domain Assumption Edge */}
          <button
            type="button"
            onClick={() => setShowAddEdge((v) => !v)}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#F4F5F7] hover:bg-[#EAECEF] border border-[#E5E7EB] text-[11px] font-medium text-[#14171D] transition-colors"
          >
            <Plus className="w-3 h-3" />
            <span>Domain Edge</span>
          </button>

          {/* Synthetic Ground Truth Verification Toggle (Strictly Post-Hoc) */}
          {gtComparison && (
            <button
              type="button"
              onClick={() => setShowGroundTruth((v) => !v)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-[11px] font-semibold transition-colors ${
                showGroundTruth
                  ? 'bg-[#14171D] border-[#14171D] text-white'
                  : 'bg-[#F4F5F7] border-[#E5E7EB] text-[#14171D] hover:bg-[#EAECEF]'
              }`}
            >
              <Eye className="w-3 h-3" />
              <span>Ground Truth</span>
            </button>
          )}

          {/* Assumptions & Limitations */}
          <button
            type="button"
            onClick={() => setShowAssumptions((v) => !v)}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full border text-[11px] font-medium transition-colors ${
              showAssumptions
                ? 'bg-[#D8CEF4] border-[#C4B5F0] text-[#14171D]'
                : 'bg-[#F4F5F7] border-[#E5E7EB] text-[#14171D] hover:bg-[#EAECEF]'
            }`}
          >
            <Info className="w-3 h-3" />
            <span>Assumptions</span>
          </button>
        </div>
      </div>

      {/* Optional Domain Edge Popover */}
      {showAddEdge && (
        <form
          onSubmit={handleSubmitDomainEdge}
          className="px-4 py-2.5 bg-[#FFFFFF] border-b border-[#E5E7EB] flex flex-wrap items-center gap-2 text-xs z-10"
        >
          <span className="text-[11px] font-semibold text-[#14171D]">Add Domain Assumption:</span>
          <select
            value={newEdgeSource}
            onChange={(e) => setNewEdgeSource(e.target.value)}
            className="rounded-xl bg-[#F4F5F7] border border-[#E5E7EB] px-2.5 py-1 text-xs text-[#14171D]"
          >
            <option value="">Source variable...</option>
            {graph.nodes.map((n) => (
              <option key={n.id} value={n.id}>
                {n.id}
              </option>
            ))}
          </select>
          <span className="text-[#6B7280]">→</span>
          <select
            value={newEdgeTarget}
            onChange={(e) => setNewEdgeTarget(e.target.value)}
            className="rounded-xl bg-[#F4F5F7] border border-[#E5E7EB] px-2.5 py-1 text-xs text-[#14171D]"
          >
            <option value="">Target variable...</option>
            {graph.nodes.map((n) => (
              <option key={n.id} value={n.id}>
                {n.id}
              </option>
            ))}
          </select>
          <button
            type="submit"
            className="px-3 py-1 rounded-full bg-[#14171D] text-white font-semibold text-[11px]"
          >
            Apply & Re-fit SCM
          </button>
          <button
            type="button"
            onClick={() => setShowAddEdge(false)}
            className="ml-auto text-[#6B7280] hover:text-[#14171D]"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </form>
      )}

      {/* Ground Truth Comparison Strip (Demo Only) */}
      {showGroundTruth && gtComparison && (
        <div className="px-4 py-2 bg-[#FEE5A5]/65 border-b border-[#F4CE74] flex flex-wrap items-center justify-between gap-2 text-[11px] z-10">
          <div className="flex items-center gap-2 text-[#14171D]">
            <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
            <span>
              <strong>Synthetic Ground-Truth Check</strong> (never exposed to discovery):
            </span>
          </div>
          <div className="flex items-center gap-2 font-mono text-[#14171D]">
            <span className="px-2 py-0.5 rounded-full bg-white">
              Precision {(gtComparison.precision * 100).toFixed(0)}%
            </span>
            <span className="px-2 py-0.5 rounded-full bg-white">
              Recall {(gtComparison.recall * 100).toFixed(0)}%
            </span>
            <span className="px-2 py-0.5 rounded-full bg-[#14171D] text-white font-semibold">
              F1 {gtComparison.f1_score.toFixed(2)}
            </span>
            <span className="px-2 py-0.5 rounded-full bg-white">
              SHD {gtComparison.structural_hamming_distance}
            </span>
          </div>
        </div>
      )}

      {/* Collapsible Assumptions & Limitations Banner */}
      {showAssumptions && (
        <div className="px-4 py-3 bg-[#FFFFFF] border-b border-[#E5E7EB] text-[11px] space-y-2 z-10 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="font-bold text-[#14171D]">
              Causal Identifiability Assumptions & Limitations ({graph.engine_description})
            </span>
            <button
              type="button"
              onClick={() => setShowAssumptions(false)}
              className="text-[#6B7280] hover:text-[#14171D]"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <ul className="space-y-1 text-[#4B5563] list-disc pl-4">
            {graph.assumptions?.map((a, idx) => (
              <li key={idx}>{a}</li>
            ))}
          </ul>
          {graph.limitations?.length > 0 && (
            <div className="pt-2 border-t border-[#E5E7EB] space-y-1 text-[#92400E]">
              {graph.limitations.map((l, idx) => (
                <p key={idx} className="flex items-start gap-1.5">
                  <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                  <span>{l}</span>
                </p>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Main Interactive React Flow Canvas */}
      <div className="flex-1 relative min-h-[380px]">
        <ReactFlow
          nodes={flowNodes}
          edges={flowEdges}
          nodeTypes={nodeTypes}
          fitView
          fitViewOptions={{ padding: 0.2 }}
          minZoom={0.45}
          maxZoom={1.6}
          onNodeClick={(_, node) => setSelectedElement({ type: 'node', data: node.data })}
          onEdgeClick={(_, edge) => setSelectedElement({ type: 'edge', data: edge.data })}
          onPaneClick={() => setSelectedElement(null)}
          proOptions={{ hideAttribution: true }}
        >
          <Background color="#CBD5E1" gap={22} size={1.2} />
          <Controls showInteractive={false} />
          <MiniMap
            nodeColor={(n) => {
              if (n.data?.role === 'outcome') return '#FAD4EC';
              if (n.data?.role === 'root_cause') return '#FEE5A5';
              return '#D5E5E2';
            }}
            maskColor="rgba(244, 245, 247, 0.72)"
            pannable
            zoomable
          />
        </ReactFlow>

        {/* Clean Floating Pastel Legend */}
        <div className="absolute top-3 left-3 pointer-events-none flex flex-wrap items-center gap-3 px-3 py-1.5 rounded-full bg-white/95 border border-[#E5E7EB] shadow-xs text-[10px] font-medium text-[#4B5563]">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#FEE5A5] border border-[#F4CE74]" />
            Root Cause
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#FAD4EC] border border-[#F0B8DC]" />
            Outcome
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#D8CEF4] border border-[#14171D]" />
            do(X)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 border-t border-dashed border-[#6B7280]" />
            Domain / Uncertain
          </span>
        </div>
      </div>

      {/* Compact White Bottom Inspector Bar */}
      <div className="px-4 py-3 bg-[#FFFFFF] border-t border-[#E5E7EB] min-h-[70px] flex items-center justify-between gap-4">
        {!selectedElement ? (
          <div className="flex flex-wrap items-center justify-between w-full gap-2 text-[11px] text-[#6B7280]">
            <span>
              Click any <strong className="text-[#14171D]">node</strong> or{' '}
              <strong className="text-[#14171D]">directed edge</strong> to inspect structural
              equations, bootstrap stability, and causal vs. correlational strength.
            </span>
            <span className="font-mono text-[10px] px-2.5 py-1 rounded-full bg-[#F4F5F7] text-[#4B5563]">
              {graph.nodes.length} nodes · {graph.edges.length} edges · {graph.n_bootstrap} bootstraps
            </span>
          </div>
        ) : selectedElement.type === 'node' ? (
          <div className="flex flex-wrap items-center justify-between w-full gap-3">
            <div className="space-y-0.5 min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-xs font-bold text-[#14171D]">
                  {selectedElement.data.label}
                </span>
                <span className="text-[10px] font-mono uppercase px-2 py-0.5 rounded-full bg-[#D8CEF4] text-[#14171D] font-semibold">
                  {selectedElement.data.role.replace('_', ' ')}
                </span>
                <span className="text-[11px] font-mono text-[#6B7280]">
                  SCM CV R² = {Number(selectedElement.data.explained_r2 || 0).toFixed(2)}
                </span>
              </div>
              <p className="text-[11px] text-[#6B7280]">
                Causal effect on {graph.outcome}:{' '}
                <span className="font-mono font-semibold text-[#14171D]">
                  {selectedElement.data.total_standardized_effect >= 0 ? '+' : ''}
                  {Number(selectedElement.data.total_standardized_effect).toFixed(2)}σ
                </span>
                {' · '}Pearson r:{' '}
                <span className="font-mono text-[#4B5563]">
                  {Number(selectedElement.data.pearson_correlation_with_outcome).toFixed(2)}
                </span>
                {' · '}Parents:{' '}
                <span className="text-[#14171D] font-medium">
                  {selectedElement.data.parents?.length
                    ? selectedElement.data.parents.join(', ')
                    : 'None (Exogenous)'}
                </span>
              </p>
            </div>
            {selectedElement.data.role !== 'outcome' && (
              <button
                type="button"
                onClick={() => onSelectVariableForSim(selectedElement.data.id)}
                className="px-3.5 py-1.5 rounded-full bg-[#14171D] hover:bg-[#262B35] text-white text-[11px] font-semibold shrink-0"
              >
                Intervene on {selectedElement.data.label}
              </button>
            )}
          </div>
        ) : (
          <div className="flex flex-wrap items-center justify-between w-full gap-3">
            <div className="space-y-0.5 min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-xs font-bold text-[#14171D]">
                  {selectedElement.data.source} → {selectedElement.data.target}
                </span>
                <span
                  className={`text-[10px] font-mono uppercase px-2 py-0.5 rounded-full font-semibold ${
                    selectedElement.data.origin === 'domain_assumption'
                      ? 'bg-[#FEE5A5] text-[#14171D]'
                      : 'bg-[#D5E5E2] text-[#14171D]'
                  }`}
                >
                  {selectedElement.data.origin === 'domain_assumption'
                    ? 'Domain Assumption'
                    : selectedElement.data.origin === 'ground_truth_missed'
                      ? 'Missed Ground Truth'
                      : 'Discovered'}
                </span>
                {showGroundTruth && selectedElement.data.matches_ground_truth !== undefined && (
                  <span
                    className={`text-[10px] font-mono px-2 py-0.5 rounded-full font-semibold ${
                      selectedElement.data.matches_ground_truth
                        ? 'bg-[#D5E5E2] text-emerald-900'
                        : 'bg-[#FAD4EC] text-rose-900'
                    }`}
                  >
                    {selectedElement.data.matches_ground_truth ? 'Matches GT' : 'Not in GT'}
                  </span>
                )}
              </div>
              {selectedElement.data.origin === 'ground_truth_missed' ? (
                <p className="text-[11px] text-[#6B7280]">{selectedElement.data.mechanism}</p>
              ) : (
                <p className="text-[11px] font-mono text-[#4B5563]">
                  Std β = {Number(selectedElement.data.standardized_weight).toFixed(3)} · Raw slope ={' '}
                  {Number(selectedElement.data.raw_weight).toFixed(4)} · Partial r ={' '}
                  {Number(selectedElement.data.partial_correlation).toFixed(3)} · p ={' '}
                  {Number(selectedElement.data.p_value).toExponential(1)}
                  {selectedElement.data.bootstrap_stability !== null &&
                    selectedElement.data.bootstrap_stability !== undefined &&
                    ` · Bootstrap stability = ${(selectedElement.data.bootstrap_stability * 100).toFixed(0)}%`}
                </p>
              )}
            </div>
            {selectedElement.data.origin !== 'ground_truth_missed' && (
              <button
                type="button"
                onClick={() =>
                  onRemoveEdge(selectedElement.data.source, selectedElement.data.target)
                }
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-full bg-[#F4F5F7] hover:bg-[#FAD4EC] border border-[#E5E7EB] text-[11px] font-medium text-[#14171D] shrink-0 transition-colors"
              >
                <Trash2 className="w-3 h-3" />
                <span>Remove Edge</span>
              </button>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
