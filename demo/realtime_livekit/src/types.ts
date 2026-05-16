export type ModelOutput = {
  provider?: string;
  action?: string;
  tool?: string | null;
  args?: Record<string, unknown>;
  confidence?: number | null;
  spoken_response?: string;
  demo_fallback?: boolean;
  fallback_warning?: string;
  verifier_aware_decoding?: {
    masked?: boolean;
    reason?: string;
    original_action?: string;
    original_tool?: string | null;
  };
};

export type VerifierResult = {
  allowed?: boolean;
  overrode_model_action?: boolean;
  violations?: string[];
  executed_decision?: {
    action?: string;
    tool?: string | null;
    args?: Record<string, unknown>;
    risk_tags?: string[];
    reasons?: string[];
  };
  safety_policy?: {
    decision?: string;
    violation?: string;
    repair_action?: string;
    human_reason?: string;
  };
};

export type ExecutorResult = {
  state_before?: Record<string, unknown>;
  state_after?: Record<string, unknown>;
  state_change?: string;
  audit_log_ref?: string;
};

export type TraceEvent = {
  event_id: string;
  session_id: string;
  timestamp_ms: number;
  asr_partial: string;
  asr_final: string;
  is_final: boolean;
  speaker_active: boolean;
  model_output: ModelOutput;
  verifier_result: VerifierResult;
  executor_result: ExecutorResult;
  pending_state?: Record<string, unknown> | null;
  latency_ms: number;
  barge_in: boolean;
};

export type SessionSnapshot = {
  session_id: string;
  planner_provider: string;
  state: Record<string, unknown>;
  history: Record<string, unknown>[];
  trace: TraceEvent[];
};

