from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import json
import io

from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel
import chromadb

from search_chain import search_shoes, search_and_explain
from langchain_openai import ChatOpenAI

# 로컬에 있는 이미지를 직접 서비스
from fastapi.staticfiles import StaticFiles

app = FastAPI(
    title="나이키 신발 챗봇 API",
    description="나이키 신발 추천을 위한 멀티모달 챗봇 API",
    version="1.0.0"
)

# 이미지 폴더를 정적으로 서빙
app.mount("/images", StaticFiles(directory="image_jpg"), name="images")

# CORS 설정 (프론트에서 접근 허용)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 추후 프론트 도메인으로 제한 가능
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# Pydantic 모델 정의
# =========================

class SearchRequest(BaseModel):
    query: str
    n_results: int = 3

class ProductInfo(BaseModel):
    id: str
    product_name: str
    price: Optional[str] = None
    category: str
    image_path: str
    description: str
    similarity: Optional[float] = None

class SearchResponse(BaseModel):
    success: bool
    message: str
    results: List[ProductInfo]
    total_count: int

class ChatRequest(BaseModel):
    message: str
    user_id: Optional[str] = None

class ChatResponse(BaseModel):
    success: bool
    message: str
    recommendations: List[ProductInfo]
    ai_response: str

# =========================
# 모델/LLM 초기화
# =========================

def load_clip_model():
    model = CLIPModel.from_pretrained("patrickjohncyh/fashion-clip")
    processor = CLIPProcessor.from_pretrained("patrickjohncyh/fashion-clip")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return model, processor, device

# 전역에서 한 번만 로드
model, processor, device = load_clip_model()

# LLM 초기화
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,

)

# 전역 Chroma 클라이언트
chroma_client = chromadb.PersistentClient(path="nike_db")
collection = chroma_client.get_collection("nike_shoes_multimodal")


# =========================
# 유틸 함수들
# =========================

def get_image_embedding(image_file):
    """이미지 파일에서 임베딩 생성 (512차원, L2 정규화)"""
    try:
        # 이미지 로드
        if isinstance(image_file, bytes):
            image = Image.open(io.BytesIO(image_file)).convert("RGB")
        else:
            image = Image.open(image_file).convert("RGB")

        # 전처리 → tensor
        inputs = processor(images=image, return_tensors="pt", padding=True)

        # 디바이스 맞추기
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # 임베딩 추출
        with torch.no_grad():
            image_features = model.get_image_features(**inputs)
            image_features = F.normalize(image_features, p=2, dim=-1)

        return image_features[0].detach().cpu().tolist()

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"이미지 임베딩 생성 중 오류: {str(e)}")


def search_similar_images(image_embedding, n_results=3):
    """이미지 임베딩을 사용하여 유사한 신발 검색"""
    try:
        results = collection.query(
            query_embeddings=[image_embedding],
            n_results=n_results,
            include=["metadatas", "documents", "distances"]
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"이미지 검색 중 오류: {str(e)}")


def generate_korean_description(product_info):
    """LLM으로 자연어 설명 생성"""
    try:
        # product_info 안에는 아래 키들이 들어오게 될 예정:
        # id, product_name, price, category, image_path, description(원본/혹은 요약전임)
        base_desc_block = f"""
제품명: {product_info.get('product_name', '')}
카테고리: {product_info.get('category', '')}
가격: {product_info.get('price', '')}원
기본 설명(원문): {product_info.get('description', '')}
"""

        response = llm.invoke([
            {
                "role": "system",
                "content": (
                    "너는 나이키 매장 직원이야. 아래 신발 리스트를 한국어로 아주 간단히 요약해. "
                    "각 제품의 용도(예: 러닝, 농구, 일상)와 간단한 장점만 bullet 3줄 이내로 정리해. "
                    "말투는 짧고 정보형으로."
                )
            },
            {
                "role": "user",
                "content": base_desc_block
            }
        ])
        return response.content.strip()

    except Exception as e:
        print(f"[WARN] 설명 생성 중 오류: {str(e)}")
        # 실패하면 그냥 원문 설명 반환
        return product_info.get('description', '')


def safe_extract_fields(result_item):
    """
    search_shoes() 결과나 image_search() 결과에서
    product_name/price/category 등을 일관되게 뽑아주는 헬퍼.
    """
    metadata = result_item.get("metadata", {}) or {}
    document_raw = result_item.get("document", "")
    parsed_doc = {}

    # document 필드가 JSON 문자열이라면 파싱
    if isinstance(document_raw, str) and document_raw.strip().startswith("{"):
        try:
            parsed_doc = json.loads(document_raw)
        except Exception:
            parsed_doc = {}

    # product_id / name 후보
    # DB 인덱싱 시 어떤 필드를 metadatas에 넣었는지에 따라 조정 가능
    product_id = (
        metadata.get("product_id")
        or parsed_doc.get("id")
        or result_item.get("id")
        or ""
    )

    product_name = (
        metadata.get("product_name")
        or parsed_doc.get("id")  # 제품명이 따로 없으면 ID라도
        or ""
    )

    price_val = (
        metadata.get("price")
        or parsed_doc.get("price")
        or ""
    )

    category_val = (
        metadata.get("category")
        or parsed_doc.get("category")
        or ""
    )

    image_path_val = (
        metadata.get("image_path")
        or ""
    )

    # description 후보: parsed_doc 전체를 그대로 쓰면 너무 기니까 우선 design/style/functionality 같은 요약 파트 합쳐도 됨
    # 지금은 raw document 그대로 쓴다.
    description_val = (
        metadata.get("description")
        or document_raw
        or ""
    )

    return {
        "id": product_id,
        "product_name": product_name,
        "price": str(price_val) if price_val != "" else "",
        "category": category_val,
        "image_path": image_path_val,
        "description": description_val,
        "similarity": result_item.get("distance", None),
    }


def convert_search_results_to_products(results_list):
    """
    - text_search의 results (search_shoes)
    - image_search의 formatted_results
    공통으로 받아서 ProductInfo 리스트로 변환
    + 각 product에 대해 한글 설명 생성해 description 교체
    """
    products = []
    for item in results_list:
        base_info = safe_extract_fields(item)

        # 자연스러운 한글 설명 생성
        # natural_desc = generate_korean_description(base_info)
        # base_info["description"] = natural_desc

        # ProductInfo로 변환 (FastAPI 응답 스키마용)
        products.append(ProductInfo(
            id=base_info["id"],
            product_name=base_info["product_name"],
            price=base_info["price"],
            category=base_info["category"],
            image_path=base_info["image_path"],
            description=base_info["description"],
            similarity=base_info["similarity"],
        ))

    return products
@app.get("/")
async def root():
    return {
        "message": "나이키 신발 챗봇 API",
        "version": "1.0.0",
        "endpoints": {
            "text_search": "/api/search/text",
            "image_search": "/api/search/image",
            "chat": "/api/chat",
            "health": "/api/health",
        }
    }

import time
@app.post("/api/search/text", response_model=SearchResponse)
async def text_search(request: SearchRequest):
    """
    텍스트 기반 신발 검색
    1. 사용자가 준 query로 search_shoes 실행
    2. 결과를 ProductInfo 리스트로 변환
    3. search_and_explain으로 한글 설명 메시지 생성
    """
    try:
        t0 = time.time()
        raw_results = search_shoes(request.query, n_results=request.n_results)

        t1 = time.time()
        print(f"[⏱️ 1단계] search_shoes() 완료: {t1 - t0:.2f}초")

        if not raw_results:
            return SearchResponse(
                success=True,
                message="검색 결과가 없습니다.",
                results=[],
                total_count=0
            )

        products = convert_search_results_to_products(raw_results)
        t2 = time.time()
        print(f"[⏱️ 2단계] convert_search_results_to_products() 완료: {t2 - t1:.2f}초")

        explanation = search_and_explain(request.query)
        t3 = time.time()
        print(f"[⏱️ 3단계] search_and_explain() 완료: {t3 - t2:.2f}초")

        print(f"[✅ 전체 처리시간] {t3 - t0:.2f}초\n")


        return SearchResponse(
            success=True,
            message=explanation,
            results=products,
            total_count=len(products)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"텍스트 검색 중 오류: {str(e)}")


@app.post("/api/search/image", response_model=SearchResponse)
async def image_search(file: UploadFile = File(...), n_results: int = 3):
    """
    이미지 기반 신발 검색
    1. 업로드된 이미지 → CLIP 임베딩
    2. 해당 임베딩으로 Chroma에서 유사한 이미지 검색
    3. 결과를 ProductInfo 리스트로 변환
    4. LLM으로 설명
    """
    try:
        contents = await file.read()
        image_embedding = get_image_embedding(contents)

        raw_results = search_similar_images(image_embedding, n_results)

        if not raw_results.get("ids") or not raw_results["ids"][0]:
            return SearchResponse(
                success=True,
                message="검색 결과가 없습니다.",
                results=[],
                total_count=0
            )

        # raw_results는 batched 형태라 재구조화 필요
        formatted_results = []
        for i in range(len(raw_results['ids'][0])):
            formatted_results.append({
                "id": raw_results['ids'][0][i],
                "metadata": raw_results['metadatas'][0][i],
                "document": raw_results['documents'][0][i],
                "distance": raw_results['distances'][0][i],
            })

        products = convert_search_results_to_products(formatted_results)
        explanation = search_and_explain("이미지와 유사한 신발을 추천해줘")

        return SearchResponse(
            success=True,
            message=explanation,
            results=products,
            total_count=len(products)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"이미지 검색 중 오류: {str(e)}")


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    일반 대화 + 추천
    1. 사용자의 자연어 메시지를 그대로 query로 사용
    2. 검색 결과를 ProductInfo 리스트로 변환
    3. LLM 설명을 ai_response로 반환
    """
    try:
        raw_results = search_shoes(request.message, n_results=3)

        if not raw_results:
            return ChatResponse(
                success=True,
                message="검색 결과가 없습니다.",
                recommendations=[],
                ai_response="요청하신 조건에 맞는 신발을 찾지 못했습니다. 다른 스타일이나 색상도 말씀해보시겠어요?"
            )

        products = convert_search_results_to_products(raw_results)
        explanation = search_and_explain(request.message)

        return ChatResponse(
            success=True,
            message="추천 결과를 찾았습니다!",
            recommendations=products,
            ai_response=explanation
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"챗봇 응답 생성 중 오류: {str(e)}")


@app.get("/api/health")
async def health_check():
    return {"status": "healthy", "message": "API가 정상적으로 작동 중입니다."}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)