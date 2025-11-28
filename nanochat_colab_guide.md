# Nanochat Google Colab 실행 가이드 (초보자용)

이 가이드는 Andrej Karpathy의 [nanochat](https://github.com/karpathy/nanochat) 프로젝트를 Google Colab에서 실행하는 방법을 초보자도 따라할 수 있도록 상세히 설명합니다.

---

## 목차
1. [nanochat이란?](#1-nanochat이란)
2. [사전 준비사항](#2-사전-준비사항)
3. [Google Colab 설정](#3-google-colab-설정)
4. [환경 설정](#4-환경-설정)
5. [레포지토리 클론 및 설치](#5-레포지토리-클론-및-설치)
6. [데이터 준비](#6-데이터-준비)
7. [모델 학습](#7-모델-학습)
8. [추론 및 테스트](#8-추론-및-테스트)
9. [문제 해결](#9-문제-해결)

---

## 1. nanochat이란?

nanochat은 Andrej Karpathy가 만든 미니멀한 ChatGPT 클론입니다.

**주요 특징:**
- 약 8,000줄의 코드로 구성
- PyTorch 기반
- 전체 학습 파이프라인 포함 (토크나이저 → 사전학습 → SFT → 추론)
- 약 $100, 4시간으로 학습 가능 (8xH100 기준)

**Colab에서의 제한사항:**
- 무료 Colab: T4 GPU (16GB VRAM) - 작은 모델만 가능
- Colab Pro: A100 GPU (40GB/80GB VRAM) - 더 큰 모델 가능
- 전체 학습은 시간이 오래 걸리므로, 데모/테스트 목적으로 사용 권장

---

## 2. 사전 준비사항

### 필요한 것
- Google 계정 (Gmail)
- 인터넷 연결
- (권장) Google Colab Pro 또는 Pro+ 구독

### Colab 무료 vs Pro 비교

| 기능 | 무료 | Pro ($9.99/월) | Pro+ ($49.99/월) |
|------|------|----------------|------------------|
| GPU | T4 (16GB) | T4, V100, A100 | A100 우선 할당 |
| 런타임 | 최대 12시간 | 최대 24시간 | 최대 24시간 |
| 메모리 | 12.7GB | 최대 52GB | 최대 52GB |
| 학습 가능 여부 | 매우 작은 모델만 | 중간 크기 모델 | 권장 |

---

## 3. Google Colab 설정

### Step 3.1: Colab 노트북 생성

1. 브라우저에서 [Google Colab](https://colab.research.google.com/) 접속
2. **"새 노트북"** 클릭 (또는 파일 → 새 노트북)
3. 노트북 이름을 `nanochat_training.ipynb`로 변경

### Step 3.2: GPU 런타임 설정 (매우 중요!)

1. 상단 메뉴에서 **런타임** → **런타임 유형 변경** 클릭
2. **하드웨어 가속기**를 **GPU**로 선택
3. (Pro 사용자) **GPU 유형**에서 **A100** 또는 **V100** 선택
4. **저장** 클릭

### Step 3.3: GPU 확인

첫 번째 셀에 다음 코드를 입력하고 실행 (Shift+Enter):

```python
# GPU 확인
!nvidia-smi
```

출력에서 GPU 이름과 메모리를 확인하세요:
- **Tesla T4**: 16GB (무료 버전)
- **Tesla V100**: 16GB
- **A100-SXM4**: 40GB 또는 80GB (Pro)

---

## 4. 환경 설정

### Step 4.1: 시스템 정보 확인

```python
# 시스템 정보 확인
import torch
print(f"Python 버전: {!python --version}")
print(f"PyTorch 버전: {torch.__version__}")
print(f"CUDA 사용 가능: {torch.cuda.is_available()}")
print(f"GPU 이름: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
print(f"GPU 메모리: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB" if torch.cuda.is_available() else "N/A")
```

### Step 4.2: uv 패키지 매니저 설치

nanochat은 `uv`라는 새로운 파이썬 패키지 매니저를 사용합니다:

```python
# uv 설치
!curl -LsSf https://astral.sh/uv/install.sh | sh

# PATH에 추가
import os
os.environ['PATH'] = f"/root/.local/bin:{os.environ['PATH']}"

# 설치 확인
!uv --version
```

### Step 4.3: 필수 시스템 패키지 설치

```python
# 시스템 패키지 업데이트 및 설치
!apt-get update -qq
!apt-get install -y -qq build-essential curl git
```

---

## 5. 레포지토리 클론 및 설치

### Step 5.1: nanochat 레포지토리 클론

```python
# 작업 디렉토리로 이동
%cd /content

# 기존 폴더가 있으면 삭제
!rm -rf nanochat

# 레포지토리 클론
!git clone https://github.com/karpathy/nanochat.git

# 폴더로 이동
%cd nanochat

# 파일 구조 확인
!ls -la
```

### Step 5.2: 의존성 설치

```python
# uv를 사용하여 의존성 설치
!uv sync

# 또는 pip으로 직접 설치 (uv가 안 될 경우)
# !pip install torch numpy tiktoken requests tqdm wandb
```

### Step 5.3: 추가 의존성 설치

```python
# 추가 필수 패키지
!pip install tiktoken transformers datasets huggingface_hub
```

---

## 6. 데이터 준비

### Step 6.1: 데이터셋 옵션

nanochat은 FineWeb-EDU 데이터셋을 사용합니다. Colab에서는 저장 공간과 시간 제한으로 전체 데이터셋 사용이 어려우므로, 샘플 데이터로 테스트합니다.

**옵션 A: 미리 준비된 작은 데이터셋 사용 (권장)**

```python
# Hugging Face에서 작은 샘플 데이터 다운로드
from huggingface_hub import snapshot_download

# 작업 디렉토리 생성
!mkdir -p /content/nanochat/data/fineweb_edu

# 샘플 데이터 다운로드 (시간이 걸릴 수 있음)
# 참고: 실제 학습에는 전체 데이터가 필요합니다
```

**옵션 B: 직접 작은 데이터셋 생성**

```python
# 간단한 테스트용 데이터 생성
import json
import os

# 데이터 디렉토리 생성
os.makedirs('/content/nanochat/data/sample', exist_ok=True)

# 샘플 텍스트 데이터 (테스트용)
sample_texts = [
    "인공지능은 컴퓨터 과학의 한 분야입니다.",
    "딥러닝은 인공 신경망을 기반으로 합니다.",
    "자연어 처리는 AI의 중요한 응용 분야입니다.",
    "ChatGPT는 대규모 언어 모델입니다.",
    # 실제 학습에는 수백만 개의 텍스트가 필요합니다
]

with open('/content/nanochat/data/sample/train.txt', 'w') as f:
    for text in sample_texts:
        f.write(text + '\n')

print("샘플 데이터 생성 완료!")
```

### Step 6.2: 토크나이저 준비

```python
# tiktoken 토크나이저 사용 (GPT-4와 동일)
import tiktoken

# 토크나이저 로드
enc = tiktoken.get_encoding("cl100k_base")

# 테스트
test_text = "Hello, nanochat!"
tokens = enc.encode(test_text)
print(f"원본: {test_text}")
print(f"토큰: {tokens}")
print(f"디코딩: {enc.decode(tokens)}")
```

---

## 7. 모델 학습

### Step 7.1: Colab용 학습 설정 (매우 중요!)

Colab의 GPU 메모리 제한으로 인해 하이퍼파라미터를 조정해야 합니다:

```python
# GPU 메모리 확인 및 설정 결정
import torch

gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"GPU 메모리: {gpu_memory:.1f} GB")

# 메모리에 따른 권장 설정
if gpu_memory < 20:  # T4 (16GB)
    print("\n=== T4 GPU 감지 - 매우 작은 모델 사용 ===")
    config = {
        'depth': 4,           # 레이어 수 (기본: 20)
        'width': 512,         # 히든 크기 (기본: 1280)
        'heads': 8,           # 어텐션 헤드 수 (기본: 10)
        'batch_size': 4,      # 배치 크기 (기본: 32)
        'seq_len': 512,       # 시퀀스 길이 (기본: 1024)
    }
elif gpu_memory < 50:  # V100/A100-40GB
    print("\n=== 중간 GPU 감지 - 작은 모델 사용 ===")
    config = {
        'depth': 8,
        'width': 768,
        'heads': 12,
        'batch_size': 8,
        'seq_len': 1024,
    }
else:  # A100-80GB
    print("\n=== 대형 GPU 감지 - 중간 모델 사용 ===")
    config = {
        'depth': 12,
        'width': 1024,
        'heads': 16,
        'batch_size': 16,
        'seq_len': 1024,
    }

print(f"\n권장 설정: {config}")
```

### Step 7.2: 학습 스크립트 작성 (단순화 버전)

```python
%%writefile /content/nanochat/train_colab.py
"""
Colab용 nanochat 학습 스크립트 (단순화 버전)
"""
import os
import torch
import torch.nn as nn
from torch.nn import functional as F
import math
import tiktoken

# ========== 설정 ==========
class Config:
    # 모델 설정 (Colab T4용 - 매우 작게)
    vocab_size = 100277  # cl100k_base 토크나이저
    block_size = 512     # 시퀀스 길이
    n_layer = 4          # 트랜스포머 레이어 수
    n_head = 8           # 어텐션 헤드 수
    n_embd = 512         # 임베딩 차원
    dropout = 0.1

    # 학습 설정
    batch_size = 4
    learning_rate = 3e-4
    max_iters = 1000     # 테스트용으로 짧게
    eval_interval = 100
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

config = Config()

# ========== 모델 정의 ==========
class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = nn.Dropout(config.dropout)
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                             .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # Flash attention 또는 일반 attention
        if hasattr(F, 'scaled_dot_product_attention'):
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.dropout(att)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.dropout(self.c_proj(y))
        return y

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class NanoChat(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying

        # 파라미터 수 계산
        n_params = sum(p.numel() for p in self.parameters())
        print(f"모델 파라미터 수: {n_params/1e6:.2f}M")

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        pos = torch.arange(0, t, dtype=torch.long, device=device)

        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)

        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

# ========== 학습 함수 ==========
def train():
    print(f"학습 디바이스: {config.device}")

    # 모델 생성
    model = NanoChat(config).to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    # 토크나이저
    enc = tiktoken.get_encoding("cl100k_base")

    # 간단한 학습 데이터 (데모용)
    sample_text = """
    인공지능(AI)은 인간의 학습, 추론, 지각, 그리고 자연어 이해 등의 지적 능력을
    컴퓨터 프로그램으로 실현한 기술입니다. 딥러닝은 인공 신경망을 기반으로 하는
    머신러닝의 한 분야로, 대량의 데이터로부터 자동으로 특징을 학습합니다.

    ChatGPT는 OpenAI가 개발한 대규모 언어 모델로, 인간과 자연스러운 대화를
    나눌 수 있습니다. 이 모델은 트랜스포머 아키텍처를 기반으로 하며,
    대량의 텍스트 데이터로 사전학습된 후 인간 피드백을 통해 미세조정됩니다.
    """ * 100  # 데이터 반복하여 늘림

    tokens = enc.encode(sample_text)
    tokens = torch.tensor(tokens, dtype=torch.long)
    print(f"학습 토큰 수: {len(tokens)}")

    # 학습 루프
    model.train()
    for iter in range(config.max_iters):
        # 랜덤 배치 샘플링
        ix = torch.randint(len(tokens) - config.block_size, (config.batch_size,))
        x = torch.stack([tokens[i:i+config.block_size] for i in ix])
        y = torch.stack([tokens[i+1:i+config.block_size+1] for i in ix])
        x, y = x.to(config.device), y.to(config.device)

        # Forward & Backward
        logits, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # 로깅
        if iter % config.eval_interval == 0:
            print(f"iter {iter}: loss {loss.item():.4f}")

    print("\n학습 완료!")
    return model, enc

if __name__ == "__main__":
    model, enc = train()

    # 생성 테스트
    print("\n=== 텍스트 생성 테스트 ===")
    model.eval()
    prompt = "인공지능은"
    input_ids = torch.tensor([enc.encode(prompt)], device=config.device)
    output = model.generate(input_ids, max_new_tokens=50, temperature=0.8, top_k=40)
    print(enc.decode(output[0].tolist()))
```

### Step 7.3: 학습 실행

```python
# 학습 실행
%cd /content/nanochat
!python train_colab.py
```

### Step 7.4: 실제 nanochat 스크립트 실행 (고급)

원본 nanochat 스크립트를 사용하려면:

```python
# Colab용으로 배치 크기 줄여서 실행
%cd /content/nanochat

# 단일 GPU 실행 (torchrun 없이)
!python train.py \
    --device_batch_size=2 \
    --total_batch_size=32 \
    --sequence_length=512 \
    --num_iterations=100 \
    --model_depth=4
```

**주의:** 원본 스크립트는 데이터셋 준비가 필요합니다. 위 명령어는 데이터가 준비된 후에만 작동합니다.

---

## 8. 추론 및 테스트

### Step 8.1: 학습된 모델 로드 및 테스트

```python
# 모델이 학습되었다면 아래 코드로 테스트
import torch
import tiktoken

# 토크나이저 로드
enc = tiktoken.get_encoding("cl100k_base")

# 모델 로드 (학습 후 저장했다면)
# model.load_state_dict(torch.load('model.pt'))
# model.eval()

# 텍스트 생성 함수
def generate_text(model, prompt, max_length=100):
    model.eval()
    with torch.no_grad():
        input_ids = torch.tensor([enc.encode(prompt)], device='cuda')
        output = model.generate(
            input_ids,
            max_new_tokens=max_length,
            temperature=0.7,
            top_k=50
        )
        return enc.decode(output[0].tolist())

# 테스트 (model이 정의된 경우)
# print(generate_text(model, "오늘 날씨가"))
```

### Step 8.2: 대화형 인터페이스

```python
# 간단한 대화형 인터페이스
def chat(model, enc):
    print("=== NanoChat 대화 시작 (종료하려면 'quit' 입력) ===\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() == 'quit':
            break

        # 프롬프트 포맷팅
        prompt = f"User: {user_input}\nAssistant:"

        # 생성
        response = generate_text(model, prompt, max_length=100)

        # 응답 추출
        response = response.split("Assistant:")[-1].strip()
        print(f"Assistant: {response}\n")

# 사용: chat(model, enc)
```

---

## 9. 문제 해결

### 문제 1: CUDA Out of Memory (OOM)

```python
# 해결책 1: 배치 크기 줄이기
config.batch_size = 2  # 또는 1

# 해결책 2: 시퀀스 길이 줄이기
config.block_size = 256

# 해결책 3: 모델 크기 줄이기
config.n_layer = 2
config.n_embd = 256

# 해결책 4: 메모리 정리
import gc
gc.collect()
torch.cuda.empty_cache()
```

### 문제 2: 런타임 연결 끊김

```python
# Google Drive에 체크포인트 저장
from google.colab import drive
drive.mount('/content/drive')

# 모델 저장
torch.save(model.state_dict(), '/content/drive/MyDrive/nanochat_checkpoint.pt')

# 모델 로드
model.load_state_dict(torch.load('/content/drive/MyDrive/nanochat_checkpoint.pt'))
```

### 문제 3: uv 설치 실패

```python
# pip으로 직접 설치
!pip install torch torchvision torchaudio
!pip install tiktoken transformers datasets numpy tqdm
```

### 문제 4: 데이터셋 다운로드 느림

```python
# Hugging Face 캐시를 Google Drive로 설정
import os
os.environ['HF_HOME'] = '/content/drive/MyDrive/hf_cache'
```

---

## 추가 리소스

- [nanochat GitHub](https://github.com/karpathy/nanochat)
- [nanochat Discussion](https://github.com/karpathy/nanochat/discussions/1)
- [Karpathy의 설명](https://x.com/karpathy/status/1977755427569111362)
- [nanochat 데모](https://nanochat.karpathy.ai/)

---

## 전체 Colab 노트북 예시

아래는 복사-붙여넣기로 바로 실행 가능한 전체 노트북입니다:

```python
# ===== 셀 1: GPU 확인 =====
!nvidia-smi

# ===== 셀 2: 환경 설정 =====
!pip install tiktoken torch

import torch
print(f"CUDA: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")

# ===== 셀 3: 레포지토리 클론 =====
%cd /content
!rm -rf nanochat
!git clone https://github.com/karpathy/nanochat.git
%cd nanochat

# ===== 셀 4: 학습 스크립트 실행 =====
# (위의 train_colab.py 내용을 사용)
# !python train_colab.py

# ===== 셀 5: 결과 확인 =====
# 학습된 모델로 텍스트 생성
```

---

**작성자 노트:**
이 가이드는 교육 목적으로 작성되었습니다. 실제 production 수준의 모델을 학습하려면 더 많은 GPU 자원과 데이터가 필요합니다. Colab에서는 개념 이해와 실험 목적으로 사용하시기 바랍니다.
