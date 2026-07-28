<script setup>
import DefaultTheme from 'vitepress/theme'
import ReadingModeWidget from './components/ReadingModeWidget.vue'

const { Layout } = DefaultTheme
</script>

<template>
  <Layout>
    <template #nav-bar-content-after>
      <ReadingModeWidget location="navbar" />
    </template>
    <template #layout-bottom>
      <ReadingModeWidget location="floating" />
    </template>
  </Layout>
</template>
