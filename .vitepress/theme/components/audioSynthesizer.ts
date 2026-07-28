export type SoundType = 'white' | 'pink' | 'brown' | 'rain' | 'waves' | 'campfire';

export interface SoundOption {
  id: SoundType;
  name: string;
  icon: string;
  desc: string;
}

export const SOUND_OPTIONS: SoundOption[] = [
  { id: 'white', name: '纯白噪音', icon: '⚪', desc: '全频段遮噪，快速屏蔽干扰' },
  { id: 'pink', name: '粉红噪音', icon: '🌸', desc: '柔和自然，如春风拂叶' },
  { id: 'brown', name: '深沉棕音', icon: '🪵', desc: '低频重音，如远山瀑布' },
  { id: 'rain', name: '细雨绵绵', icon: '🌧️', desc: '窗外雨声，静心阅读' },
  { id: 'waves', name: '海浪拍岸', icon: '🌊', desc: '低频潮汐，韵律推拉' },
  { id: 'campfire', name: '篝火柴火', icon: '🔥', desc: '温热柴音，治愈辟啪' }
];

export class AmbientAudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private currentSource: AudioNode | null = null;
  private lfo: OscillatorNode | null = null;
  private crackleTimer: number | null = null;
  private isPlaying = false;
  private currentType: SoundType = 'pink';
  private volume = 0.5;
  private autoStopMinutes = 0;
  private autoStopTimer: number | null = null;

  public setVolume(val: number) {
    this.volume = Math.max(0, Math.min(1, val));
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.05);
    }
  }

  public getVolume(): number {
    return this.volume;
  }

  public getIsPlaying(): boolean {
    return this.isPlaying;
  }

  public getCurrentType(): SoundType {
    return this.currentType;
  }

  public getAutoStopMinutes(): number {
    return this.autoStopMinutes;
  }

  private initCtx() {
    if (typeof window === 'undefined') return;
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.volume;
      this.masterGain.connect(this.ctx.destination);
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume();
    }
  }

  public async play(type?: SoundType) {
    if (typeof window === 'undefined') return;
    if (type) {
      this.currentType = type;
    }
    this.initCtx();
    if (!this.ctx || !this.masterGain) return;

    this.stopCurrent();

    this.isPlaying = true;
    const ctx = this.ctx;

    // Create 5s audio buffer for smooth loop
    const bufferSize = ctx.sampleRate * 5;
    const buffer = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
    const data = buffer.getChannelData(0);

    let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    let lastOut = 0.0;

    for (let i = 0; i < bufferSize; i++) {
      const white = Math.random() * 2 - 1;

      if (this.currentType === 'white') {
        data[i] = white * 0.25;
      } else if (this.currentType === 'pink' || this.currentType === 'rain') {
        // Paul Kellet 7-pole pink noise filter
        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.96900 * b2 + white * 0.1538520;
        b3 = 0.86650 * b3 + white * 0.3104856;
        b4 = 0.55000 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.0168980;
        data[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.045;
        b6 = white * 0.115926;
      } else if (this.currentType === 'brown' || this.currentType === 'waves' || this.currentType === 'campfire') {
        // Brownian integrated noise
        lastOut = (lastOut + (0.02 * white)) / 1.02;
        data[i] = lastOut * 1.4;
      }
    }

    const noiseSource = ctx.createBufferSource();
    noiseSource.buffer = buffer;
    noiseSource.loop = true;

    if (this.currentType === 'rain') {
      const filter = ctx.createBiquadFilter();
      filter.type = 'bandpass';
      filter.frequency.value = 1200;
      filter.Q.value = 0.7;
      noiseSource.connect(filter);
      filter.connect(this.masterGain);
      this.currentSource = noiseSource;
    } else if (this.currentType === 'waves') {
      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.value = 350;

      const waveGain = ctx.createGain();
      waveGain.gain.value = 0.5;

      const lfo = ctx.createOscillator();
      lfo.type = 'sine';
      lfo.frequency.value = 0.08; // ~12s per wave cycle

      const lfoGainNode = ctx.createGain();
      lfoGainNode.gain.value = 0.4;
      lfo.connect(lfoGainNode);
      lfoGainNode.connect(waveGain.gain);

      noiseSource.connect(filter);
      filter.connect(waveGain);
      waveGain.connect(this.masterGain);

      lfo.start();
      this.lfo = lfo;
      this.currentSource = noiseSource;
    } else if (this.currentType === 'campfire') {
      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.value = 550;

      noiseSource.connect(filter);
      filter.connect(this.masterGain);
      this.currentSource = noiseSource;

      this.startCampfireCrackles();
    } else {
      noiseSource.connect(this.masterGain);
      this.currentSource = noiseSource;
    }

    noiseSource.start();
  }

  private startCampfireCrackles() {
    if (this.crackleTimer) clearInterval(this.crackleTimer);
    this.crackleTimer = window.setInterval(() => {
      if (!this.isPlaying || !this.ctx || !this.masterGain) return;
      if (Math.random() < 0.65) {
        const popTime = this.ctx.currentTime;
        const popOsc = this.ctx.createOscillator();
        const popGain = this.ctx.createGain();
        popOsc.type = 'triangle';
        popOsc.frequency.setValueAtTime(250 + Math.random() * 700, popTime);
        popOsc.frequency.exponentialRampToValueAtTime(30, popTime + 0.018);

        popGain.gain.setValueAtTime(this.volume * (0.15 + Math.random() * 0.35), popTime);
        popGain.gain.exponentialRampToValueAtTime(0.001, popTime + 0.018);

        popOsc.connect(popGain);
        popGain.connect(this.masterGain);

        popOsc.start(popTime);
        popOsc.stop(popTime + 0.018);
      }
    }, 120);
  }

  public stopCurrent() {
    if (this.currentSource) {
      try {
        (this.currentSource as AudioBufferSourceNode).stop();
        this.currentSource.disconnect();
      } catch (e) {}
      this.currentSource = null;
    }
    if (this.lfo) {
      try {
        this.lfo.stop();
        this.lfo.disconnect();
      } catch (e) {}
      this.lfo = null;
    }
    if (this.crackleTimer) {
      clearInterval(this.crackleTimer);
      this.crackleTimer = null;
    }
    this.isPlaying = false;
  }

  public pause() {
    this.stopCurrent();
  }

  public togglePlay() {
    if (this.isPlaying) {
      this.pause();
    } else {
      this.play();
    }
  }

  public setAutoStop(minutes: number) {
    this.autoStopMinutes = minutes;
    if (this.autoStopTimer) {
      clearTimeout(this.autoStopTimer);
      this.autoStopTimer = null;
    }
    if (minutes > 0) {
      this.autoStopTimer = window.setTimeout(() => {
        this.pause();
      }, minutes * 60 * 1000);
    }
  }
}

export const ambientEngine = new AmbientAudioEngine();
