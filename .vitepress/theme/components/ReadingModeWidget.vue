<script setup lang="ts">
import { ref, onMounted, onUnmounted } from 'vue'
import { ambientEngine, SOUND_OPTIONS, SoundType } from './audioSynthesizer'

defineProps<{
  location?: 'navbar' | 'floating'
}>()

const isZenMode = ref(false)
const isPlaying = ref(false)
const currentSound = ref<SoundType>('pink')
const volume = ref(50)
const showAudioPopover = ref(false)
const autoStopMin = ref(0)

const timerOptions = [
  { label: '关闭', value: 0 },
  { label: '15分钟', value: 15 },
  { label: '30分钟', value: 30 },
  { label: '60分钟', value: 60 }
]

function updateEngineState() {
  isPlaying.value = ambientEngine.getIsPlaying()
  currentSound.value = ambientEngine.getCurrentType()
  volume.value = Math.round(ambientEngine.getVolume() * 100)
  autoStopMin.value = ambientEngine.getAutoStopMinutes()
}

function toggleZenMode() {
  isZenMode.value = !isZenMode.value
  if (typeof document !== 'undefined') {
    if (isZenMode.value) {
      document.documentElement.classList.add('zen-mode')
    } else {
      document.documentElement.classList.remove('zen-mode')
    }
  }
}

function toggleAudio() {
  ambientEngine.togglePlay()
  updateEngineState()
}

function selectSound(type: SoundType) {
  ambientEngine.play(type)
  updateEngineState()
  if (typeof localStorage !== 'undefined') {
    localStorage.setItem('zen_sound_type', type)
  }
}

function onVolumeInput(e: Event) {
  const target = e.target as HTMLInputElement
  const val = Number(target.value)
  volume.value = val
  ambientEngine.setVolume(val / 100)
  if (typeof localStorage !== 'undefined') {
    localStorage.setItem('zen_sound_vol', String(val))
  }
}

function selectTimer(min: number) {
  ambientEngine.setAutoStop(min)
  autoStopMin.value = min
}

function handleKeyDown(e: KeyboardEvent) {
  if (e.key === 'Escape' && isZenMode.value) {
    toggleZenMode()
  } else if ((e.altKey || e.metaKey) && (e.key === 'z' || e.key === 'Z')) {
    e.preventDefault()
    toggleZenMode()
  }
}

function handleClickOutside(e: MouseEvent) {
  const popover = document.querySelector('.zen-audio-popover')
  const popoverBtn = document.querySelectorAll('.audio-trigger-btn')
  let isClickInsideTrigger = false;
  popoverBtn.forEach(btn => {
    if (btn.contains(e.target as Node)) isClickInsideTrigger = true;
  });

  if (showAudioPopover.value && popover && !popover.contains(e.target as Node) && !isClickInsideTrigger) {
    showAudioPopover.value = false
  }
}

onMounted(() => {
  if (typeof window !== 'undefined') {
    window.addEventListener('keydown', handleKeyDown)
    window.addEventListener('click', handleClickOutside)

    // Restore saved options
    const savedType = localStorage.getItem('zen_sound_type') as SoundType | null
    if (savedType && SOUND_OPTIONS.some(s => s.id === savedType)) {
      currentSound.value = savedType
    }
    const savedVol = localStorage.getItem('zen_sound_vol')
    if (savedVol) {
      const volNum = Number(savedVol)
      if (!isNaN(volNum)) {
        volume.value = volNum
        ambientEngine.setVolume(volNum / 100)
      }
    }
    updateEngineState()
  }
})

onUnmounted(() => {
  if (typeof window !== 'undefined') {
    window.removeEventListener('keydown', handleKeyDown)
    window.removeEventListener('click', handleClickOutside)
  }
})
</script>

<template>
  <!-- 顶部导航栏中挂载的快捷按钮 -->
  <div v-if="location === 'navbar'" class="zen-nav-group">
    <button 
      class="zen-nav-btn"
      :class="{ active: isZenMode }"
      @click="toggleZenMode"
      title="切换纯净阅读模式 (Alt+Z)"
    >
      <span>📖</span>
      <span>{{ isZenMode ? '退出纯净' : '纯净阅读' }}</span>
    </button>

    <button 
      class="zen-nav-btn audio-nav-btn"
      :class="{ active: isPlaying }"
      @click="toggleAudio"
      title="播放/暂停阅读背景白噪音"
    >
      <span v-if="isPlaying" class="audio-waves">
        <span /><span /><span />
      </span>
      <span v-else>🎧</span>
      <span>{{ isPlaying ? '播放中' : '白噪音' }}</span>
    </button>
  </div>

  <!-- 底部固定悬浮控制条 (始终常驻右下角) -->
  <div v-else-if="location === 'floating'" class="zen-floating-container">
    <div class="zen-floating-bar" :class="{ 'is-zen': isZenMode }">
      <!-- 纯净模式退出按钮 (仅纯净模式显示) -->
      <button v-if="isZenMode" class="zen-bar-btn primary" @click="toggleZenMode" title="退出纯净模式 (Esc)">
        <span>✨ 退出纯净</span>
      </button>

      <div v-if="isZenMode" class="zen-divider" />

      <!-- 快捷播放/暂停按钮 -->
      <button class="zen-bar-btn audio-play-btn" @click="toggleAudio" :title="isPlaying ? '暂停背景音' : '播放背景音'">
        <span v-if="isPlaying" class="audio-waves">
          <span /><span /><span />
        </span>
        <span v-else>🎧</span>
        <span>{{ isPlaying ? '暂停' : '白噪音' }}</span>
      </button>

      <!-- 白噪音面板切换 -->
      <button 
        class="zen-bar-btn audio-trigger-btn"
        :class="{ active: showAudioPopover }"
        @click.stop="showAudioPopover = !showAudioPopover"
        title="设置白噪音与音量"
      >
        <span>⚙️</span>
      </button>

      <!-- 音频设置 Popover -->
      <div v-if="showAudioPopover" class="zen-audio-popover" @click.stop>
        <div class="popover-header">
          <span>🎧 阅读背景音量与声效</span>
          <span class="sub-text">Web Audio 合成</span>
        </div>

        <!-- 音效选择网格 -->
        <div class="sound-grid">
          <div
            v-for="snd in SOUND_OPTIONS"
            :key="snd.id"
            class="sound-card"
            :class="{ active: currentSound === snd.id && isPlaying }"
            @click="selectSound(snd.id)"
          >
            <span>{{ snd.icon }}</span>
            <span>{{ snd.name }}</span>
          </div>
        </div>

        <!-- 音量滑块 -->
        <div class="vol-slider-row">
          <span>🔈</span>
          <input 
            type="range" 
            min="0" 
            max="100" 
            :value="volume" 
            @input="onVolumeInput" 
          />
          <span class="vol-text">{{ volume }}%</span>
        </div>

        <!-- 定时关闭选择器 -->
        <div class="timer-row">
          <span>⏱️ 定时关闭：</span>
          <div class="timer-btn-group">
            <button
              v-for="opt in timerOptions"
              :key="opt.value"
              class="timer-opt-btn"
              :class="{ active: autoStopMin === opt.value }"
              @click="selectTimer(opt.value)"
            >
              {{ opt.label }}
            </button>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
