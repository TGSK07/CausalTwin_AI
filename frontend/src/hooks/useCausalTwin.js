import { useCallback, useEffect, useState } from 'react';
import {
  checkHealth,
  loadSyntheticDataset,
  runCausalDiscovery,
  runInterventionSimulation,
  runMinimumCostOptimization,
  uploadDatasetFile,
} from '../services/api';

export function useCausalTwin() {
  const [backendStatus, setBackendStatus] = useState('checking'); // checking | online | offline
  const [busyAction, setBusyAction] = useState(null); // null | 'loading_data' | 'discovering' | 'simulating' | 'optimizing'
  const [error, setError] = useState(null);

  // Step 1: Dataset & Profile
  const [datasetId, setDatasetId] = useState(null);
  const [profile, setProfile] = useState(null);
  const [selectedOutcome, setSelectedOutcome] = useState('');
  const [outcomeGoal, setOutcomeGoal] = useState('minimize');
  const [selectedVariables, setSelectedVariables] = useState([]);
  const [timestampCol, setTimestampCol] = useState('');
  const [outcomeConfirmed, setOutcomeConfirmed] = useState(false);
  const [outcomeBannerDismissed, setOutcomeBannerDismissed] = useState(false);

  // Step 2: Causal Discovery & SCM
  const [method, setMethod] = useState('direct_lingam');
  const [alpha, setAlpha] = useState(0.05);
  const [outcomeAsSink, setOutcomeAsSink] = useState(true);
  const [modelType, setModelType] = useState('linear');
  const [baselineMode, setBaselineMode] = useState('auto');
  const [domainEdges, setDomainEdges] = useState([]);
  const [forbiddenEdges, setForbiddenEdges] = useState([]);
  const [discoveryResult, setDiscoveryResult] = useState(null);
  const [showGroundTruth, setShowGroundTruth] = useState(false);
  const [selectedElement, setSelectedElement] = useState(null); // { type: 'node'|'edge', data }

  // Step 3: Simulation do(X = x)
  const [interventionVar, setInterventionVar] = useState('');
  const [interventionValue, setInterventionValue] = useState(0);
  const [simulationResult, setSimulationResult] = useState(null);

  // Step 4: Minimum-Cost Optimization
  const [targetThreshold, setTargetThreshold] = useState(25);
  const [maxVariables, setMaxVariables] = useState(2);
  const [constraints, setConstraints] = useState({});
  const [costMode, setCostMode] = useState('normalized_effort');
  const [costUnitLabel, setCostUnitLabel] = useState('effort (σ)');
  const [optimizationResult, setOptimizationResult] = useState(null);

  // UI active tab in Right Panel
  const [rightTab, setRightTab] = useState('simulate'); // 'simulate' | 'recommend'

  useEffect(() => {
    let active = true;
    checkHealth()
      .then(() => {
        if (active) setBackendStatus('online');
      })
      .catch(() => {
        if (active) setBackendStatus('offline');
      });
    return () => {
      active = false;
    };
  }, []);

  const hydrateFromProfile = useCallback((id, prof) => {
    setDatasetId(id);
    setProfile(prof);
    setSelectedOutcome(prof.suggested_outcome || '');
    setOutcomeGoal(prof.outcome_goal || 'minimize');
    setSelectedVariables(prof.auto_selected_variables || prof.usable_variables || []);
    setTimestampCol(prof.suggested_timestamp || '');
    setOutcomeConfirmed(!prof.needs_confirmation);
    setOutcomeBannerDismissed(false);
    setDomainEdges([]);
    setForbiddenEdges([]);
    setDiscoveryResult(null);
    setSimulationResult(null);
    setOptimizationResult(null);
    setSelectedElement(null);
    setShowGroundTruth(false);
  }, []);

  const executeDiscovery = useCallback(
    async (overrideParams = {}) => {
      const dsId = overrideParams.datasetId ?? datasetId;
      const outCol = overrideParams.outcome ?? selectedOutcome;
      const vars = overrideParams.selectedVariables ?? selectedVariables;
      if (!dsId || !outCol) return null;

      setError(null);
      setBusyAction('discovering');
      try {
        const res = await runCausalDiscovery({
          dataset_id: dsId,
          outcome: outCol,
          outcome_goal: overrideParams.outcomeGoal ?? outcomeGoal,
          selected_variables: vars,
          timestamp_col: (overrideParams.timestampCol ?? timestampCol) || null,
          method: overrideParams.method ?? method,
          alpha: overrideParams.alpha ?? alpha,
          outcome_as_sink: overrideParams.outcomeAsSink ?? outcomeAsSink,
          model_type: overrideParams.modelType ?? modelType,
          domain_edges: overrideParams.domainEdges ?? domainEdges,
          forbidden_edges: overrideParams.forbiddenEdges ?? forbiddenEdges,
          baseline_mode: overrideParams.baselineMode ?? baselineMode,
        });

        setDiscoveryResult(res);
        setOutcomeConfirmed(true);
        setSimulationResult(null);
        setOptimizationResult(null);
        setSelectedElement(null);
        setConstraints(res.default_constraints || {});
        setTargetThreshold(res.default_threshold ?? 25);
        setCostMode(res.cost_mode || 'normalized_effort');
        setCostUnitLabel(res.cost_unit_label || 'effort (σ)');

        // Prefer top actionable root cause or actionable causal ancestor as default simulation lever
        const resConstraints = res.default_constraints || {};
        const actionableRoot = (res.graph?.root_causes || []).find(
          (rc) => resConstraints[rc.variable]?.actionable !== false
        )?.variable;
        const actionableAncestor = (res.graph?.ancestors_of_outcome || []).find(
          (v) => resConstraints[v]?.actionable !== false
        );
        const firstRoot =
          actionableRoot ||
          actionableAncestor ||
          res.graph?.root_causes?.[0]?.variable ||
          res.graph?.ancestors_of_outcome?.[0] ||
          Object.keys(res.baseline || {}).find((k) => k !== outCol) ||
          '';
        setInterventionVar(firstRoot);
        if (firstRoot && res.baseline && res.baseline[firstRoot] !== undefined) {
          setInterventionValue(Number(res.baseline[firstRoot]));
        }
        return res;
      } catch (err) {
        setError(err.message || 'Causal discovery failed.');
        return null;
      } finally {
        setBusyAction(null);
      }
    },
    [
      datasetId,
      selectedOutcome,
      selectedVariables,
      outcomeGoal,
      timestampCol,
      method,
      alpha,
      outcomeAsSink,
      modelType,
      domainEdges,
      forbiddenEdges,
      baselineMode,
    ]
  );

  const handleLoadSynthetic = useCallback(async () => {
    setError(null);
    setBusyAction('loading_data');
    try {
      const data = await loadSyntheticDataset();
      setBackendStatus('online');
      hydrateFromProfile(data.dataset_id, data.profile);
      // Automatically run causal discovery on the synthetic demo so the user immediately sees the graph
      await executeDiscovery({
        datasetId: data.dataset_id,
        outcome: data.profile.suggested_outcome,
        outcomeGoal: data.profile.outcome_goal,
        selectedVariables: data.profile.usable_variables,
        timestampCol: data.profile.suggested_timestamp,
        domainEdges: [],
        forbiddenEdges: [],
      });
    } catch (err) {
      setError(err.message || 'Failed to load synthetic demonstration dataset.');
    } finally {
      setBusyAction(null);
    }
  }, [hydrateFromProfile, executeDiscovery]);

  const handleUploadFile = useCallback(
    async (file) => {
      if (!file) return;
      setError(null);
      setBusyAction('loading_data');
      try {
        const data = await uploadDatasetFile(file);
        setBackendStatus('online');
        hydrateFromProfile(data.dataset_id, data.profile);
        // Zero-config: auto-run causal discovery with semantic priors & smart defaults
        if (data.profile?.causal_ready && data.profile?.suggested_outcome) {
          await executeDiscovery({
            datasetId: data.dataset_id,
            outcome: data.profile.suggested_outcome,
            outcomeGoal: data.profile.outcome_goal,
            selectedVariables:
              data.profile.auto_selected_variables || data.profile.usable_variables,
            timestampCol: data.profile.suggested_timestamp,
            domainEdges: [],
            forbiddenEdges: [],
          });
        }
      } catch (err) {
        setError(err.message || 'Failed to upload dataset.');
      } finally {
        setBusyAction(null);
      }
    },
    [hydrateFromProfile, executeDiscovery]
  );

  const handleSelectInterventionVar = useCallback(
    (varName) => {
      setInterventionVar(varName);
      if (discoveryResult?.baseline && discoveryResult.baseline[varName] !== undefined) {
        setInterventionValue(Number(discoveryResult.baseline[varName]));
      }
    },
    [discoveryResult]
  );

  const handleSimulate = useCallback(
    async (customInterventions = null) => {
      if (!datasetId || !discoveryResult) return;
      const inter = customInterventions || {
        [interventionVar]: Number(interventionValue),
      };
      if (!Object.keys(inter).length) return;

      setError(null);
      setBusyAction('simulating');
      try {
        const res = await runInterventionSimulation({
          dataset_id: datasetId,
          interventions: inter,
        });
        setSimulationResult(res.simulation);
      } catch (err) {
        setError(err.message || 'Intervention simulation failed.');
      } finally {
        setBusyAction(null);
      }
    },
    [datasetId, discoveryResult, interventionVar, interventionValue]
  );

  const handleOptimize = useCallback(async () => {
    if (!datasetId || !discoveryResult) return;
    setError(null);
    setBusyAction('optimizing');
    try {
      // Detect whether user entered custom unit costs on an uploaded dataset
      const isDemo = Boolean(profile?.is_synthetic_demo);
      const anyCustomCost = Object.values(constraints).some(
        (c) => c.unit_cost !== null && c.unit_cost !== '' && !Number.isNaN(Number(c.unit_cost))
      );
      const resolvedCostMode = isDemo
        ? 'demo_operational'
        : anyCustomCost
          ? 'user_defined'
          : 'normalized_effort';
      const resolvedCostLabel =
        resolvedCostMode === 'demo_operational'
          ? 'USD'
          : resolvedCostMode === 'user_defined'
            ? 'cost units'
            : 'effort (σ)';

      const sanitizedConstraints = {};
      for (const [v, cfg] of Object.entries(constraints)) {
        sanitizedConstraints[v] = {
          actionable: Boolean(cfg.actionable),
          min_bound: Number(cfg.min_bound),
          max_bound: Number(cfg.max_bound),
          unit_cost:
            cfg.unit_cost === null || cfg.unit_cost === '' || Number.isNaN(Number(cfg.unit_cost))
              ? null
              : Number(cfg.unit_cost),
          fixed_cost:
            cfg.fixed_cost === null || cfg.fixed_cost === '' || Number.isNaN(Number(cfg.fixed_cost))
              ? 0
              : Number(cfg.fixed_cost),
          unit: cfg.unit || '',
        };
      }

      const res = await runMinimumCostOptimization({
        dataset_id: datasetId,
        target_threshold: Number(targetThreshold),
        outcome_goal: outcomeGoal,
        max_variables: Number(maxVariables),
        constraints: sanitizedConstraints,
        cost_mode: resolvedCostMode,
        cost_unit_label: resolvedCostLabel,
      });
      setCostMode(res.optimization.cost_mode);
      setCostUnitLabel(res.optimization.cost_unit_label);
      setOptimizationResult(res.optimization);
    } catch (err) {
      setError(err.message || 'Optimization failed.');
    } finally {
      setBusyAction(null);
    }
  }, [
    datasetId,
    discoveryResult,
    profile,
    constraints,
    targetThreshold,
    outcomeGoal,
    maxVariables,
  ]);

  const handleAddDomainEdge = useCallback(
    async (source, target) => {
      if (!source || !target || source === target) return;
      const exists = domainEdges.some((e) => e.source === source && e.target === target);
      if (exists) return;
      const next = [...domainEdges, { source, target }];
      const nextForbidden = forbiddenEdges.filter(
        (e) => !(e.source === source && e.target === target)
      );
      setDomainEdges(next);
      setForbiddenEdges(nextForbidden);
      await executeDiscovery({ domainEdges: next, forbiddenEdges: nextForbidden });
    },
    [domainEdges, forbiddenEdges, executeDiscovery]
  );

  const handleRemoveEdge = useCallback(
    async (source, target) => {
      const nextDomain = domainEdges.filter((e) => !(e.source === source && e.target === target));
      const nextForbidden = [...forbiddenEdges, { source, target }];
      setDomainEdges(nextDomain);
      setForbiddenEdges(nextForbidden);
      await executeDiscovery({ domainEdges: nextDomain, forbiddenEdges: nextForbidden });
    },
    [domainEdges, forbiddenEdges, executeDiscovery]
  );

  const handleApplyRecommendationToGraph = useCallback((candidate) => {
    if (!candidate?.simulation) return;
    setSimulationResult(candidate.simulation);
    const firstAction = candidate.actions?.[0];
    if (firstAction) {
      setInterventionVar(firstAction.variable);
      setInterventionValue(Number(firstAction.recommended_value));
    }
  }, []);

  // Compute current active workflow step (1..4)
  const currentStep = !profile
    ? 1
    : !discoveryResult
      ? 1
      : optimizationResult
        ? 4
        : simulationResult
          ? 3
          : 2;

  return {
    backendStatus,
    busyAction,
    error,
    setError,
    currentStep,
    // Step 1
    datasetId,
    profile,
    selectedOutcome,
    setSelectedOutcome,
    outcomeGoal,
    setOutcomeGoal,
    selectedVariables,
    setSelectedVariables,
    timestampCol,
    setTimestampCol,
    outcomeConfirmed,
    setOutcomeConfirmed,
    outcomeBannerDismissed,
    setOutcomeBannerDismissed,
    handleLoadSynthetic,
    handleUploadFile,
    // Step 2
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
    domainEdges,
    forbiddenEdges,
    discoveryResult,
    showGroundTruth,
    setShowGroundTruth,
    selectedElement,
    setSelectedElement,
    executeDiscovery,
    handleAddDomainEdge,
    handleRemoveEdge,
    // Step 3
    interventionVar,
    handleSelectInterventionVar,
    interventionValue,
    setInterventionValue,
    simulationResult,
    setSimulationResult,
    handleSimulate,
    // Step 4
    targetThreshold,
    setTargetThreshold,
    maxVariables,
    setMaxVariables,
    constraints,
    setConstraints,
    costMode,
    costUnitLabel,
    optimizationResult,
    handleOptimize,
    handleApplyRecommendationToGraph,
    // UI
    rightTab,
    setRightTab,
  };
}
