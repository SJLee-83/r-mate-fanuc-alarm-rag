# R-Mate - FANUC 알람 대응 RAG 에이전트

FANUC R-30iA Mate Controller 유지보수 매뉴얼을 근거로 SRVO 알람 코드나 증상 질문에 출처가 포함된 한국어 조치 가이드를 답하는 RAG 에이전트입니다. 매뉴얼 PDF를 알람 단위로 잘라 Chroma에 저장하고, LangGraph 조건부 라우팅으로 검색한 뒤 Gemini가 답변을 생성합니다.

![알람 코드 질의와 조치 가이드](docs/images/demo-query.png)

![조치 절차와 출처 표기](docs/images/demo-sources.png)

## 기술 스택

| 영역 | 사용 기술 |
|---|---|
| 언어 | Python 3.12 |
| PDF 파싱 | pdfplumber |
| 임베딩 | google-genai, `gemini-embedding-001` 768차원 |
| 벡터 DB | ChromaDB 로컬 파일 모드 |
| 오케스트레이션 | LangGraph `StateGraph` 조건부 라우팅 |
| 답변 생성 | google-genai, `gemini-2.5-flash` |
| 화면 | Streamlit |
| 테스트 | pytest 63개 |

## 작동 로직

### 구성

인덱싱은 PDF를 한 번 읽어 Chroma에 적재하는 단계이고, 질의는 적재된 Chroma를 검색해 답변을 만드는 단계입니다.

```mermaid
flowchart LR
    subgraph IDX["인덱싱: src/index/pipeline.py"]
        PDF["매뉴얼 PDF 261쪽"] --> LOAD["pdf_loader<br/>쪽별 텍스트, 머리말과 푸터 및 캡션 제거"]
        LOAD --> PARSE["chunk_parser<br/>알람 1개 = 청크 1개, 93청크"]
        PARSE --> TAG["metadata_tagger<br/>코드, 쪽번호, 제목 등 메타데이터"]
        TAG --> EMB["embedder<br/>gemini-embedding-001 768d"]
        EMB --> DB[("Chroma<br/>fanuc_manual")]
    end
    subgraph ASK["질의: src/agent/pipeline.py ask"]
        UI["Streamlit app.py"] --> G["LangGraph 상태 머신"]
        G --> RET["Retriever<br/>질문 임베딩 + 유사도 검색"]
        RET --> DB
        G --> GEN["answer_generator<br/>gemini-2.5-flash"]
        GEN --> UI
    end
```

### 마커 기반 청킹

매뉴얼의 알람 항목은 `(번호) SRVO-NNN 제목`, `(Explanation)`, `(Action N)` 마커가 반복되는 구조입니다. 알람 정의 줄을 경계로 삼아 알람 하나를 청크 하나로 자르고, 마커를 기준으로 설명과 조치를 나눕니다. 쪽이 바뀌어도 다음 정의 줄이 나오기 전까지는 같은 청크로 유지합니다. 본문의 `(SRVO-072)` 같은 괄호 참조는 경계로 쓰지 않고 연관 코드 메타데이터로만 저장합니다. 마커가 없는 알람은 `fallback`으로 표시하며, 이 매뉴얼의 93개 청크는 모두 마커형입니다.

| 측정 | 값 |
|---|---|
| 매뉴얼 쪽수 / SRVO가 나오는 쪽 | 261쪽 / 49쪽 |
| `See Section` 참조 문구 | 3회 |
| 괄호 참조 `(SRVO-NNN)` | 15회, 6쪽 |
| `(Explanation)` 마커가 있는 쪽 | 39/49쪽, 79.6% |
| `(Action)` 마커가 있는 쪽 | 40/49쪽, 81.6% |
| 생성 청크 | 93개: 마커형 93, fallback형 0 |

청크 메타데이터는 `error_code`, `page_no`, `title`, `content_type`, `severity_hint`, `parsed_by`, `related_codes`로 구성됩니다.

### 검색과 답변 흐름

`ask()`는 LangGraph 상태 머신을 실행합니다. 노드는 5개이고, LLM을 호출하는 노드는 `answer` 하나입니다.

```mermaid
flowchart TD
    S(["질문"]) --> O["orchestrate<br/>정규식으로 SRVO 코드 추출 후 정규형으로 변환"]
    O --> R["retrieve<br/>코드가 있으면 error_code 필터 검색, 없으면 일반 검색"]
    R -->|"결과 있음"| A["answer<br/>Gemini가 한국어 조치 가이드 생성"]
    R -->|"필터 검색 0건"| C["clear_filter<br/>필터 해제, retried=True"]
    C -->|"1회만 재진입"| R
    R -->|"재시도 후에도 0건, 또는 코드 없는 질문 0건"| N["not_found<br/>고정 메시지, LLM 호출 없음"]
    A --> E(["답변 + 출처 + 검색 모드"])
    N --> E
```

- **코드 추출**: `SRVO-?\d{3}` 정규식을 대소문자 구분 없이 적용합니다. `srvo-062`나 `srvo062` 입력도 `SRVO-062`로 정규화해 필터 누락을 막습니다.
- **재시도**: 필터 검색 결과가 0건일 때만 필터를 해제하고 일반 검색을 한 번 더 수행합니다. `retried` 상태로 무한 반복을 방지합니다.
- **검색 모드**: 결과에 `filtered`, `unfiltered`, `unfiltered_fallback`, `none` 중 하나가 담깁니다. `unfiltered_fallback`은 요청한 코드와 다른 출처일 수 있으므로 출처의 `error_code`로 확인합니다.
- **답변 프롬프트**: 제공된 매뉴얼 발췌 내용에만 근거하고 안전 주의사항을 먼저 안내하도록 지시합니다.
- **임베딩 호출**: 무료 티어가 큰 배치에서 429 오류를 반환하므로 배치 크기를 1로 두고, 429 오류에만 지수 대기 재시도를 적용합니다.

## 폴더 역할

```
src/
├── parsing/     PDF 로드와 노이즈 제거, 마커 기반 청킹, 메타데이터 태깅
├── index/       임베딩, Chroma 적재, 인덱싱 파이프라인 run_indexing
├── retrieval/   질문 임베딩과 Chroma 유사도 검색, 에러코드 필터
├── agent/       Gemini 답변 생성, ask() 진입점
└── graph/       LangGraph 노드, 라우터, 그래프 조립, 상태 스키마
app.py           Streamlit 화면, ask() 호출로 답변과 검색 모드 및 출처 표시
tests/           단위와 통합 테스트, 가짜 검색기와 가짜 LLM 주입, 합성 픽스처 사용
experiments/     a2_pdf_parsing 매뉴얼 구조 측정, a6_routing_quality 25질의 및 변형 9건 라우팅 측정, a7_vector_db Chroma 동작 확인
data/raw/        매뉴얼 PDF를 직접 두는 위치
docs/images/     화면 캡처
```

`experiments/a6_routing_quality/dataset.jsonl`의 25질의는 코드 명시 10개, 코드 없음 10개, 인덱스에 없는 코드 5개로 구성됩니다. `a6` 스크립트는 검색에 실제 임베딩을 호출하고 답변 LLM만 스텁으로 대체합니다.

## 실행

매뉴얼 PDF와 `chroma_db`는 저장소에 포함하지 않습니다. PDF 파일은 직접 `data/raw/`에 배치합니다.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # GOOGLE_API_KEY, MANUAL_PDF_PATH 입력
```

인덱싱은 PDF를 파싱하고 임베딩해 Chroma에 적재합니다.

```python
import sys; sys.path.insert(0, "src")
from index.pipeline import run_indexing

run_indexing(persist_dir="chroma_db")
```

질의 실행 예시입니다.

```python
import sys; sys.path.insert(0, "src")
from agent.pipeline import ask

result = ask("SRVO-062 배터리 알람이 떴어. 어떻게 해야 해?")
print(result["answer"])           # 한국어 조치 가이드
print(result["retrieval_mode"])   # filtered | unfiltered | unfiltered_fallback | none
print(result["sources"])          # [{error_code, page_no, parsed_by}, ...]
```

화면 실행과 테스트 명령입니다.

```bash
streamlit run app.py
pytest tests/ -v
```

실험 스크립트는 프로젝트 루트에서 `python experiments/a2_pdf_parsing/explore_pdf_structure.py` 형식으로 실행합니다. `a2`와 `a7`은 PDF 또는 `chromadb`만 있으면 실행되며, `a6`는 인덱싱된 `chroma_db`와 `GOOGLE_API_KEY`가 필요합니다.
