import React from 'react';
import { AlertCircle, X } from 'lucide-react';
import Header from './components/Header';
import DataSystemPanel from './components/DataSystemPanel';
import CausalGraphPanel from './components/CausalGraphPanel';
import InterventionPanel from './components/InterventionPanel';
import { useCausalTwin } from './hooks/useCausalTwin';

export default function App() {
  const ct = useCausalTwin();

  const handleSelectVarFromGraph = (varName) => {
    ct.handleSelectInterventionVar(varName);
    ct.setRightTab('simulate');
  };

  return (
    <div className="h-screen w-screen overflow-hidden bg-[#F4F5F7] text-[#14171D] flex flex-col">
      <Header
        currentStep={ct.currentStep}
        backendStatus={ct.backendStatus}
        busyAction={ct.busyAction}
        datasetName={ct.profile?.dataset_name}
      />

      {ct.error && (
        <div className="px-4 py-2 bg-[#FAD4EC] border-b border-[#F0B8DC] flex items-center justify-between gap-3 text-xs text-[#4A1938] shrink-0">
          <div className="flex items-center gap-2 min-w-0 font-medium">
            <AlertCircle className="w-4 h-4 text-[#9D174D] shrink-0" />
            <span className="truncate">{ct.error}</span>
          </div>
          <button
            type="button"
            onClick={() => ct.setError(null)}
            className="text-[#4A1938] hover:text-[#14171D] shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Three Connected Main Sections: A. Data & System | B. Causal Graph | C. Intervention & Recommendation */}
      <main className="flex-1 flex flex-col lg:flex-row min-h-0 overflow-y-auto lg:overflow-hidden">
        <DataSystemPanel
          profile={ct.profile}
          busyAction={ct.busyAction}
          selectedOutcome={ct.selectedOutcome}
          setSelectedOutcome={ct.setSelectedOutcome}
          outcomeGoal={ct.outcomeGoal}
          setOutcomeGoal={ct.setOutcomeGoal}
          selectedVariables={ct.selectedVariables}
          setSelectedVariables={ct.setSelectedVariables}
          timestampCol={ct.timestampCol}
          setTimestampCol={ct.setTimestampCol}
          outcomeBannerDismissed={ct.outcomeBannerDismissed}
          setOutcomeBannerDismissed={ct.setOutcomeBannerDismissed}
          method={ct.method}
          setMethod={ct.setMethod}
          alpha={ct.alpha}
          setAlpha={ct.setAlpha}
          outcomeAsSink={ct.outcomeAsSink}
          setOutcomeAsSink={ct.setOutcomeAsSink}
          modelType={ct.modelType}
          setModelType={ct.setModelType}
          baselineMode={ct.baselineMode}
          setBaselineMode={ct.setBaselineMode}
          discoveryResult={ct.discoveryResult}
          onLoadSynthetic={ct.handleLoadSynthetic}
          onUploadFile={ct.handleUploadFile}
          onRunDiscovery={ct.executeDiscovery}
        />

        <CausalGraphPanel
          profile={ct.profile}
          discoveryResult={ct.discoveryResult}
          simulationResult={ct.simulationResult}
          showGroundTruth={ct.showGroundTruth}
          setShowGroundTruth={ct.setShowGroundTruth}
          selectedElement={ct.selectedElement}
          setSelectedElement={ct.setSelectedElement}
          onSelectVariableForSim={handleSelectVarFromGraph}
          onLoadSynthetic={ct.handleLoadSynthetic}
          onAddDomainEdge={ct.handleAddDomainEdge}
          onRemoveEdge={ct.handleRemoveEdge}
        />

        <InterventionPanel
          profile={ct.profile}
          discoveryResult={ct.discoveryResult}
          busyAction={ct.busyAction}
          rightTab={ct.rightTab}
          setRightTab={ct.setRightTab}
          interventionVar={ct.interventionVar}
          onSelectInterventionVar={ct.handleSelectInterventionVar}
          interventionValue={ct.interventionValue}
          setInterventionValue={ct.setInterventionValue}
          simulationResult={ct.simulationResult}
          setSimulationResult={ct.setSimulationResult}
          onSimulate={ct.handleSimulate}
          outcomeGoal={ct.outcomeGoal}
          targetThreshold={ct.targetThreshold}
          setTargetThreshold={ct.setTargetThreshold}
          maxVariables={ct.maxVariables}
          setMaxVariables={ct.setMaxVariables}
          constraints={ct.constraints}
          setConstraints={ct.setConstraints}
          costMode={ct.costMode}
          costUnitLabel={ct.costUnitLabel}
          optimizationResult={ct.optimizationResult}
          onOptimize={ct.handleOptimize}
          onApplyRecommendationToGraph={ct.handleApplyRecommendationToGraph}
        />
      </main>
    </div>
  );
}
