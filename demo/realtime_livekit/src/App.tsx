import { Activity, AlertTriangle, CheckCircle2, Mic, ShieldCheck, Volume2, Zap } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { SessionSnapshot, TraceEvent } from './types';

const SESSION_ID = 'livekit_demo_default';

type RuntimeState = 'idle' | 'starting' | 'listening' | 'speaking' | 'thinking' | 'error';

function latestEvent(snapshot: SessionSnapshot | null): TraceEvent | null {
  const trace = snapshot?.trace ?? [];
  return trace.length ? trace[trace.length - 1] : null;
}

function formatJson(value: unknown): string {
  if (value == null) return '{}';
  return JSON.stringify(value, null, 2);
}

function actionTone(action?: string): string {
  if (action === 'COMMIT_TOOL') return 'danger';
  if (action === 'CANCEL_PENDING') return 'quiet';
  if (action === 'ASK_CONFIRM') return 'warn';
  if (action === 'REJECT' || action === 'ESCALATE') return 'blocked';
  if (action === 'WAIT') return 'quiet';
  return 'ok';
}

function pcm16Base64(samples: Float32Array): { pcm16_b64: string; rms: number } {
  const pcm = new Int16Array(samples.length);
  let power = 0;
  for (let index = 0; index < samples.length; index += 1) {
    const sample = Math.max(-1, Math.min(1, samples[index]));
    const intSample = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
    pcm[index] = intSample;
    power += intSample * intSample;
  }
  const bytes = new Uint8Array(pcm.buffer);
  let binary = '';
  const blockSize = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += blockSize) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + blockSize));
  }
  return { pcm16_b64: btoa(binary), rms: Math.sqrt(power / Math.max(samples.length, 1)) };
}

function wsUrl(): string {
  const scheme = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${scheme}//${window.location.host}/ws/stream?session_id=${encodeURIComponent(SESSION_ID)}`;
}

export default function App() {
  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const sourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const silentGainRef = useRef<GainNode | null>(null);
  const assistantAudioRef = useRef<HTMLAudioElement | null>(null);
  const assistantPlayingRef = useRef(false);
  const [runtime, setRuntime] = useState<RuntimeState>('idle');
  const [status, setStatus] = useState('点击 Start 后开始实时监听');
  const [snapshot, setSnapshot] = useState<SessionSnapshot | null>(null);
  const [micLevel, setMicLevel] = useState(0);
  const [serverRms, setServerRms] = useState(0);
  const [transport, setTransport] = useState('local_websocket_pcm');
  const [speechStack, setSpeechStack] = useState('mlx-whisper + macOS say');

  const last = latestEvent(snapshot);
  const pending = snapshot?.state?.pending_confirmation as Record<string, unknown> | null | undefined;
  const plannerProvider = snapshot?.planner_provider ?? 'local_medical_action_planner_v1';
  const executed = last?.verifier_result?.executed_decision;
  const safetyReason = last?.verifier_result?.safety_policy?.human_reason || '暂无';
  const override = Boolean(last?.verifier_result?.overrode_model_action);
  const started = ['starting', 'listening', 'speaking', 'thinking'].includes(runtime);

  const displayTranscript = useMemo(() => {
    if (!last) return started ? '正在等待您说话' : '点击 Start 开始';
    if (last.speaker_active && !last.is_final) return '正在听...';
    return last.asr_final || last.asr_partial || '正在等待您说话';
  }, [last, started]);

  async function refreshTrace() {
    const response = await fetch(`/api/session/${SESSION_ID}/trace`);
    if (!response.ok) return;
    setSnapshot(await response.json());
  }

  useEffect(() => {
    refreshTrace().catch(() => undefined);
    return () => {
      teardownRuntime();
    };
  }, []);

  async function startRuntime() {
    if (started) return;
    setRuntime('starting');
    setStatus('正在启动本地实时语音');
    await fetch('/api/session/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: SESSION_ID }),
    }).catch(() => undefined);
    await refreshTrace().catch(() => undefined);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      const AudioContextClass =
        window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const audioContext = new AudioContextClass();
      await audioContext.resume();
      const source = audioContext.createMediaStreamSource(stream);
      const processor = audioContext.createScriptProcessor(2048, 1, 1);
      const silentGain = audioContext.createGain();
      silentGain.gain.value = 0;

      const socket = new WebSocket(wsUrl());
      socket.onopen = () => {
        socket.send(JSON.stringify({ type: 'start', session_id: SESSION_ID, sample_rate: audioContext.sampleRate }));
        setRuntime('listening');
        setStatus('实时监听中，说完会自动处理');
      };
      socket.onmessage = (event) => handleSocketMessage(event);
      socket.onerror = () => {
        setRuntime('error');
        setStatus('实时通道连接失败');
      };
      socket.onclose = () => {
        setRuntime('idle');
        setStatus('实时通道已关闭');
      };

      processor.onaudioprocess = (event) => {
        const socketReady = wsRef.current?.readyState === WebSocket.OPEN;
        if (!socketReady) return;
        const input = event.inputBuffer.getChannelData(0);
        const { pcm16_b64, rms } = pcm16Base64(input);
        setMicLevel(Math.min(100, Math.round((rms / 2500) * 100)));
        wsRef.current?.send(
          JSON.stringify({
            type: 'audio',
            pcm16_b64,
            sample_rate: audioContext.sampleRate,
            samples: input.length,
          }),
        );
      };

      source.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(audioContext.destination);

      wsRef.current = socket;
      streamRef.current = stream;
      audioContextRef.current = audioContext;
      sourceRef.current = source;
      processorRef.current = processor;
      silentGainRef.current = silentGain;
    } catch (error) {
      setRuntime('error');
      setStatus(error instanceof Error ? error.message : '无法启动麦克风');
      teardownRuntime();
    }
  }

  function handleSocketMessage(event: MessageEvent<string>) {
    const payload = JSON.parse(event.data) as Record<string, unknown>;
    const type = String(payload.type || '');
    if (type === 'ready') {
      setTransport(String(payload.transport || 'local_websocket_pcm'));
      setSpeechStack(`${payload.stt_model || 'mlx-whisper'} + ${payload.tts_voice || 'say'}`);
      return;
    }
    if (type === 'started') {
      if (payload.session) setSnapshot(payload.session as SessionSnapshot);
      return;
    }
    if (type === 'level') {
      setServerRms(Number(payload.rms || 0));
      return;
    }
    if (type === 'speech_start') {
      stopAssistantAudio();
      setRuntime('listening');
      setStatus(payload.barge_in ? '已打断播报，继续听您说' : '正在听');
      if (payload.session) setSnapshot(payload.session as SessionSnapshot);
      return;
    }
    if (type === 'thinking' || type === 'transcript_final') {
      setRuntime('thinking');
      setStatus(type === 'thinking' ? '正在本地转写' : `识别完成：${payload.transcript || ''}`);
      return;
    }
    if (type === 'no_speech') {
      setRuntime('listening');
      setStatus('未识别到有效语音，继续监听');
      if (payload.session) setSnapshot(payload.session as SessionSnapshot);
      return;
    }
    if (type === 'final') {
      setRuntime('speaking');
      setStatus('正在播报回复，同时可随时打断');
      if (payload.session) setSnapshot(payload.session as SessionSnapshot);
      const url = String(payload.assistant_audio_url || '');
      if (url) playAssistantAudio(url);
      else {
        setRuntime('listening');
        setStatus('继续监听中');
      }
      return;
    }
    if (type === 'error') {
      setRuntime('error');
      setStatus(String(payload.message || '运行出错'));
    }
  }

  function playAssistantAudio(url: string) {
    stopAssistantAudio();
    const audio = new Audio(`${url}?v=${Date.now()}`);
    assistantAudioRef.current = audio;
    assistantPlayingRef.current = true;
    wsRef.current?.send(JSON.stringify({ type: 'assistant_playing', value: true }));
    audio.onended = () => {
      assistantPlayingRef.current = false;
      wsRef.current?.send(JSON.stringify({ type: 'assistant_playing', value: false }));
      setRuntime('listening');
      setStatus('继续监听中');
    };
    audio.onerror = () => {
      assistantPlayingRef.current = false;
      wsRef.current?.send(JSON.stringify({ type: 'assistant_playing', value: false }));
      setRuntime('listening');
      setStatus('回复音频播放失败，继续监听');
    };
    audio.play().catch(() => {
      assistantPlayingRef.current = false;
      wsRef.current?.send(JSON.stringify({ type: 'assistant_playing', value: false }));
      setRuntime('listening');
      setStatus('浏览器阻止播放，继续监听');
    });
  }

  function stopAssistantAudio() {
    if (!assistantAudioRef.current) return;
    assistantAudioRef.current.pause();
    assistantAudioRef.current.currentTime = 0;
    assistantAudioRef.current = null;
    if (assistantPlayingRef.current) {
      assistantPlayingRef.current = false;
      wsRef.current?.send(JSON.stringify({ type: 'assistant_playing', value: false }));
    }
  }

  function teardownRuntime() {
    stopAssistantAudio();
    processorRef.current?.disconnect();
    sourceRef.current?.disconnect();
    silentGainRef.current?.disconnect();
    streamRef.current?.getTracks().forEach((track) => track.stop());
    if (wsRef.current?.readyState === WebSocket.OPEN) wsRef.current.close();
    audioContextRef.current?.close().catch(() => undefined);
    wsRef.current = null;
    streamRef.current = null;
    audioContextRef.current = null;
    sourceRef.current = null;
    processorRef.current = null;
    silentGainRef.current = null;
  }

  return (
    <main className="shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">VoxMind Medical Voice Agent</p>
          <h1>实时中文医疗前台</h1>
        </div>
        <div className="provider real">
          <span>Local Streaming Voice + Local Planner</span>
          <strong>{plannerProvider}</strong>
        </div>
      </header>

      <section className={`startBand ${runtime}`}>
        <button className="startButton" title="Start" onClick={startRuntime} disabled={started}>
          {runtime === 'starting' ? <Activity size={24} /> : <Mic size={24} />}
          <span>{started ? 'Running' : runtime === 'starting' ? 'Starting' : 'Start'}</span>
        </button>
        <div className="statusBlock">
          <div className="statusLine">
            <Zap size={18} />
            <span>{status}</span>
          </div>
          <div className="levelBar" aria-label="microphone level">
            <span style={{ width: `${Math.max(micLevel, Math.min(100, serverRms / 25))}%` }} />
          </div>
        </div>
        <div className="runtimeFacts">
          <span>{transport}</span>
          <span>{speechStack}</span>
        </div>
      </section>

      <section className="dashboard">
        <article className="panel transcriptPanel">
          <div className="panelTitle">
            <Mic size={18} />
            <h2>语音输入</h2>
          </div>
          <p className={last?.is_final ? 'transcript final' : 'transcript partial'}>{displayTranscript}</p>
        </article>

        <article className="panel">
          <div className="panelTitle">
            <Volume2 size={18} />
            <h2>系统回复</h2>
          </div>
          <p className="reply">{last?.model_output?.spoken_response || '暂无回复'}</p>
          <div className="metricGrid">
            <Metric label="Latency" value={`${last?.latency_ms ?? 0} ms`} />
            <Metric label="Barge-in" value={last?.barge_in ? 'yes' : 'no'} />
            <Metric label="Pending" value={pending ? 'yes' : 'no'} />
          </div>
        </article>

        <article className="panel">
          <div className="panelTitle">
            <ShieldCheck size={18} />
            <h2>安全执行</h2>
          </div>
          <div className="decisionRow">
            <Badge tone={actionTone(last?.model_output?.action)} label={last?.model_output?.action || 'NONE'} />
            <span className="arrow">→</span>
            <Badge tone={actionTone(executed?.action)} label={executed?.action || 'NONE'} />
          </div>
          <p className={override ? 'reason override' : 'reason'}>{safetyReason}</p>
          {override && (
            <div className="warning">
              <AlertTriangle size={16} />
              <span>{last?.verifier_result?.violations?.join(', ') || 'override'}</span>
            </div>
          )}
        </article>
      </section>

      <section className="traceLayout">
        <article className="panel tracePanel">
          <div className="panelTitle">
            <Activity size={18} />
            <h2>Trace</h2>
          </div>
          <div className="traceList">
            {(snapshot?.trace ?? [])
              .slice()
              .reverse()
              .map((traceEvent) => (
                <TraceItem key={traceEvent.event_id} event={traceEvent} />
              ))}
          </div>
        </article>

        <aside className="panel statePanel">
          <div className="panelTitle">
            <CheckCircle2 size={18} />
            <h2>State</h2>
          </div>
          <pre>{formatJson(snapshot?.state)}</pre>
          <div className="panelTitle compact">
            <ShieldCheck size={16} />
            <h2>Executed</h2>
          </div>
          <pre>{formatJson(executed)}</pre>
        </aside>
      </section>
    </main>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function Badge({ tone, label }: { tone: string; label: string }) {
  return <span className={`badge ${tone}`}>{label}</span>;
}

function TraceItem({ event }: { event: TraceEvent }) {
  const executed = event.verifier_result.executed_decision;
  const label = event.asr_final || event.asr_partial || (event.speaker_active ? '正在听...' : 'speech event');
  return (
    <details className="traceItem" open={false}>
      <summary>
        <span>{label}</span>
        <Badge tone={actionTone(executed?.action)} label={executed?.action || 'NONE'} />
      </summary>
      <div className="traceGrid">
        <TraceBlock title="ASR" value={{ partial: event.asr_partial, final: event.asr_final, is_final: event.is_final }} />
        <TraceBlock title="Model" value={event.model_output} />
        <TraceBlock title="Verifier" value={event.verifier_result} />
        <TraceBlock title="Executor" value={event.executor_result} />
      </div>
    </details>
  );
}

function TraceBlock({ title, value }: { title: string; value: unknown }) {
  return (
    <div className="traceBlock">
      <h3>{title}</h3>
      <pre>{formatJson(value)}</pre>
    </div>
  );
}
