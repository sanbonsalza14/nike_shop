from langchain_openai import ChatOpenAI
import chromadb
import torch
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel
import os
from dotenv import load_dotenv

# 환경 변수 로드
load_dotenv()

# CLIP 모델 초기화 : 이미지와 텍스트를 같은 임베딩 공간으로 매핑하는 모델
model_name = "patrickjohncyh/fashion-clip"
model = CLIPModel.from_pretrained(model_name)
# CLIP 모델이 이해할 수 있는 형태로 입력을 전처리해 주는 도우미 클래스
processor = CLIPProcessor.from_pretrained(model_name)

# 모델을 디바이스로 이동 (GPU면 GPU로)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()  # 추론 모드

# Chroma DB 클라이언트 초기화
chroma_client = chromadb.PersistentClient(path="./nike_db")
collection = chroma_client.get_collection("nike_shoes_multimodal")

# LLM 초기화 (새로운 OpenAI API 사용)
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
)


def translate_to_english(text: str) -> str:
    """한글 텍스트를 영어로 번역"""
    try:
        # “설명 없이 번역만 줘”라고 시스템 프롬프트로 강제 → 깔끔한 키워드 확보.
        response = llm.invoke([
            {"role": "system",
             "content": "You are a translator. Translate the given Korean text to English. Only return the translated text without any explanation."},
            {"role": "user", "content": text}
        ])
        return response.content.strip()
    except Exception as e:
        print(f"번역 중 오류 발생: {str(e)}")
        # 번역 실패 시 원문 그대로 사용 (fallback)
        return text


def get_text_embedding(text):
    """
    사용자가 입력한 한글 질의를:
    1) 영어로 번역하고
    2) Fashion-CLIP 텍스트 임베딩으로 변환하고
    3) L2 정규화해서 (길이 1) Chroma에서 비교 가능한 벡터로 만든다.
    """
    # 1. 한글 → 영어
    english_text = translate_to_english(text)
    print(f"[INFO] 번역된 검색어: {english_text}")

    # 2. CLIPProcessor에 전달
    # 텍스트를 토큰화해서 model이 이해할 수 있는 텐서로 변환
    inputs = processor(
        text=[english_text],  # 리스트 형태로 주는 게 안정적
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77)
    # 3. 텐서를 모델과 같은 device로 이동 (GPU/CPU)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # 4. 추론 모드로 텍스트 임베딩 뽑기
    with torch.no_grad():
        text_features = model.get_text_features(**inputs)
        # 5. L2 정규화해서 길이 1짜리 유닛벡터로 맞춤
        text_features = F.normalize(text_features, p=2, dim=-1)

    # 6. CPU로 내리고 파이썬 리스트로 변환 (Chroma query에 넣기 위함)
    return text_features[0].detach().cpu().tolist()


def search_shoes(query: str, n_results: int = 3):
    """신발 검색 함수 - 기본적으로 3개 결과 반환"""
    try:
        # 1. 텍스트 임베딩 생성
        query_embedding = get_text_embedding(query)

        # 2. Chroma DB에서 검색
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["metadatas", "documents", "distances"]
        )

        # 3. 검색 결과 포맷팅
        formatted_results = []
        for i in range(len(results['ids'][0])):
            result = {
                'id': results['ids'][0][i],
                'metadata': results['metadatas'][0][i],
                'document': results['documents'][0][i],
                'distance': results['distances'][0][i]
            }
            formatted_results.append(result)

        return formatted_results
    except Exception as e:
        print(f"검색 중 오류가 발생했습니다: {str(e)}")
        return []


def search_and_explain(query):
    """검색 결과를 한글로 설명"""
    try:
        print("[INFO] 검색 시작...")

        # 1. 신발 검색 (3개 결과)
        results = search_shoes(query, n_results=3)
        if not results:
            return "검색 결과가 없습니다."

        print(f"[INFO] 검색 결과 {len(results)}개 발견")

        # 2. 검색 결과를 문자열로 변환
        result_text = ""
        for i, result in enumerate(results):
            metadata = result['metadata'] or {}
            result_text += f"""
추천 {i + 1}:
제품 ID: {metadata.get('product_id', 'N/A')}
가격: {metadata.get('price', 'N/A')}원
카테고리: {metadata.get('category', 'N/A')}
이미지 경로: {metadata.get('image_path', 'N/A')}
설명: {result['document']}
유사도 점수: {result['distance']:.4f}
"""

        print("[INFO] LLM 호출 시작...")
        # 3. LLM에 전달 → 자연어 추천 생성
        response = llm.invoke([
            {"role": "system", "content":
                (
                    "당신은 나이키 신발 전문가입니다. " 
                    "검색 결과를 바탕으로 사용자에게 친절하고 자연스럽게 추천해주세요."
                )},
            {"role": "user", "content":
                (
                    f"사용자 질문: {query}\n\n"
                    f"다음 후보 신발들을 비교/추천해줘. "
                    f"가능하면 어떤 상황(운동/일상/농구 등)에 맞는지도 말해줘:\n"
                    f"{result_text}"
                )
            }
        ])

        print("[INFO] LLM 응답 받음")
        return response.content

    except Exception as e:
        print(f"[ERROR] 검색 중 오류 발생: {str(e)}")
        return f"검색 중 오류가 발생했습니다: {str(e)}"


def test_search():
    """테스트 검색 실행"""
    query = "검정색 농구화 추천"
    print(f"\n원본 검색어: {query}")

    # 1. 신발 검색 (3개 결과)
    results = search_shoes(query, n_results=3)
    if not results:
        print("검색 결과가 없습니다.")
        return

    print(f"검색 결과 {len(results)}개 발견:")

    # 2. 각 결과 출력
    for i, result in enumerate(results):
        metadata = result['metadata']
        print(f"\n추천 {i + 1}:")
        print(f"제품 ID: {metadata.get('product_id', 'N/A')}")
        print(f"가격: {metadata.get('price', 'N/A')}원")
        print(f"카테고리: {metadata.get('category', 'N/A')}")
        print(f"이미지 경로: {metadata.get('image_path', 'N/A')}")
        print(f"설명(원문): {result['document']}")
        print(f"유사도 점수(낮을수록 유사): {result['distance']:.4f}")

    # 3. LLM을 통해 한글로 설명
    result_text = ""
    for i, result in enumerate(results):
        metadata = result['metadata']
        result_text += f"""
추천 {i + 1}:
제품 ID: {metadata.get('product_id', 'N/A')}
가격: {metadata.get('price', 'N/A')}원
카테고리: {metadata.get('category', 'N/A')}
이미지 경로: {metadata.get('image_path', 'N/A')}
설명: {result['document']}
유사도 점수: {result['distance']:.4f}
"""

    response = llm.invoke([
        {
            "role": "system",
            "content": (
                "당신은 나이키 신발 추천 전문가입니다. "
                "아래 후보들을 바탕으로, 사용자 취향에 맞게 한국어로 친근하게 설명해 주세요."
            )
        },
        {
            "role": "user",
            "content": (
                f"사용자 질문: {query}\n\n"
                f"아래 신발들을 요약/비교해서 추천해줘:\n"
                f"{result_text}"
            )
        }
    ])

    print("\n[TEST] LLM 생성 설명:")
    print(response.content)


if __name__ == "__main__":
    test_search()