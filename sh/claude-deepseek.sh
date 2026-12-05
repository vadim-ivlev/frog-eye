#!/bin/bash

# Скрипт для запуска Claude с моделью DeepSeek
# https://api-docs.deepseek.com/quick_start/agent_integrations/claude_code/

# функция для показа переменных окружения для Claude и DeepSeek
show_env() {
  echo "Переменные окружения для Claude и DeepSeek:"
  env | grep ANTHROPIC
  env | grep CLAUDE_CODE
}

# Устанавливаем переменные окружения для работы с Claude и DeepSeek

export ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic
export ANTHROPIC_AUTH_TOKEN="$DEEPSEEK_API_KEY"
export ANTHROPIC_MODEL=deepseek-flash[1m]
export ANTHROPIC_DEFAULT_OPUS_MODEL=deepseek-flash[1m]
export ANTHROPIC_DEFAULT_SONNET_MODEL=deepseek-flash[1m]
export ANTHROPIC_DEFAULT_HAIKU_MODEL=deepseek-flash
export CLAUDE_CODE_SUBAGENT_MODEL=deepseek-flash
export CLAUDE_CODE_EFFORT_LEVEL=max
export CLAUDE_CODE_AUTO_COMPACT_WINDOW=786432

# show_env

# Запуск Claude с моделью DeepSeek
claude

# Стираем переменные окружения после завершения работы с Claude и DeepSeek
unset ANTHROPIC_BASE_URL
unset ANTHROPIC_AUTH_TOKEN
unset ANTHROPIC_MODEL
unset ANTHROPIC_DEFAULT_OPUS_MODEL
unset ANTHROPIC_DEFAULT_SONNET_MODEL
unset ANTHROPIC_DEFAULT_HAIKU_MODEL
unset CLAUDE_CODE_SUBAGENT_MODEL
unset CLAUDE_CODE_EFFORT_LEVEL
# unset CLAUDE_CODE_AUTO_COMPACT_WINDOW

# show_env
