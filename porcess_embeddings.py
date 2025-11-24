import os
import json
from pathlib import Path
import chromadb
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor
# 코사인유사도 검색을 위한 길이 보정 함수 사용
import torch.nn.functional as F

# =========================
# 전역 설정
# =========================

# GPU 사용 가능 여부 확인 (cuda or cpu)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Fashion-CLIP 로드 (transformers 기반)
model_name = "patrickjohncyh/fashion-clip"
processor = CLIPProcessor.from_pretrained(model_name)
model = CLIPModel.from_pretrained(model_name).to(device)
model.eval()  # → "이미 학습 완료된 모델로 임베딩만 생성할 거야" (추론)


# =========================
# 기존 함수 유지 (내부만 수정)
# =========================

# 벡터 DB에 저장 또는 검색할 이미지 임베딩(512차원) 생성
def get_image_embedding(image_path):
    """이미지 임베딩 생성 (FashionCLIP 대신 transformers CLIP 사용)"""
    try:
        # 이미지 로드 후 RGB로 변환
        image = Image.open(image_path).convert("RGB")

        # CLIPProcessor가 알아서 resize / center crop / normalize 해줌
        inputs = processor(
            images=image,
            return_tensors="pt"
        )

        # GPU/CPU로 텐서 이동
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # 이미지 임베딩 추출
        # Fashion-CLIP 임베딩을 계산할 때는
        # 모델을 학습시키는 게 아니라,
        # 이미 학습된 모델로 결과만 뽑는 상황
        # 역전파(gradient) 필요 ❌
        # 미분 그래프 생성 필요 ❌
        # 메모리 사용량 많아질 필요 ❌
        with torch.no_grad():
            # **inputs는 “딕셔너리를 함수의 인자(argument)로 풀어서 전달”
            image_features = model.get_image_features(**inputs)
            # p-노름(p-norm) 으로 나눠서 “길이 1짜리 벡터”로 정규화
            # (벡터의 유클리드 거리, 피타고라스의 정리 느낌)
            # p=2가 표준
            # “가장 안쪽 축(마지막 차원)”을 기준으로 각 벡터를 정규화
            # → 이미지를 512차원 벡터로 변환
            # Fashion-CLIP은 ViT-B/32 기반, 최종 출력이 512차원으로 설계되어 있음
            image_features = F.normalize(image_features,p=2, dim=-1)

        # 첫 번째(유일한) 벡터를 리스트로 변환해서 반환
        embedding_list = image_features[0].cpu().tolist()
        print(f"이미지 임베딩 차원: {len(embedding_list)}")
        return embedding_list

    except Exception as e:
        print(f"이미지 임베딩 생성 중 오류 발생: {str(e)}")
        return None


# 벡터 DB에서 이미지 검색에 사용 할 사용자 입력 텍스트의 임베딩(512차원)
def get_text_embedding(text):
    """텍스트 임베딩 생성 (FashionCLIP 대신 transformers CLIP 사용)"""
    try:
        # 텍스트를 CLIPProcessor로 토크나이즈
        inputs = processor(
            text=[text],
            return_tensors="pt", # PyTorch
            padding=True
        )

        # 계산을 위해 GPU/CPU 이동
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # 텍스트 임베딩 추출
        with torch.no_grad():
            text_features = model.get_text_features(**inputs)
            text_features = F.normalize(text_features,p=2, dim=-1)

        embedding_list = text_features[0].cpu().tolist()
        print(f"텍스트 임베딩 차원: {len(embedding_list)}")
        return embedding_list

    except Exception as e:
        print(f"텍스트 임베딩 생성 중 오류 발생: {str(e)}")
        return None


# 이미지 임베딩과 함께 저장할 Documents 및 metadatas에 포함 될 파일 열기
def process_metadata(metadata_file):
    """메타데이터 파일 읽기"""
    try:
        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        return metadata
    except Exception as e:
        print(f"메타데이터 파일 읽기 중 오류 발생: {str(e)}")
        return None


def main():
    # Chroma DB 초기화 (기존 유지)
    client = chromadb.PersistentClient(path="./nike_db")

    collection = client.get_or_create_collection(
        name="nike_shoes_multimodal",
        metadata={"hnsw:space": "cosine"}  # cosine 유사도 검색
    )
    # hnsw : hnsw란? HNSW (Hierarchical Navigable Small World)
    # 빠른 근사 검색 알고리즘

    # 경로 설정 (기존 유지)
    metadata_dir = Path("metadata_v1_eng")  # 영어로 변환된 메타데이터 디렉토리
    image_dir = Path("image_jpg")          # jpg 등 이미지 디렉토리

    # 전체 메타데이터 파일을 순회하며 벡터 DB에 저장
    for metadata_file in metadata_dir.glob("*.json"):
        product_id = metadata_file.stem
        print(f"\n🧩 처리 중: {product_id}")

        try:
            # 메타데이터 읽기
            metadata = process_metadata(metadata_file)
            if not metadata:
                continue

            # 이미지 경로 찾기
            # 기존엔 glob(f"{product_id}.*")로 한 번에 처리했지만
            # 여기선 jpg/jpeg/png/webp 순회로 안정성 확보
            image_path = None
            for ext in ["jpg", "jpeg", "png", "webp"]:
                candidate = image_dir / f"{product_id}.{ext}"
                if candidate.exists():
                    image_path = candidate
                    break

            if not image_path:
                print(f"❌ 이미지 없음: {product_id}")
                continue

            # 이미지 임베딩
            image_embedding = get_image_embedding(image_path)
            if not image_embedding:
                continue

            # Chroma에 저장 (이미지 임베딩 + 전체 메타데이터 + 주요 메타정보)
            collection.add(
                ids=[product_id],
                embeddings=[image_embedding],
                documents=[json.dumps(metadata, ensure_ascii=False)],
                metadatas=[{
                    "image_path": str(image_path),
                    "category": metadata.get("category", ""),
                    "name": metadata.get("name", metadata.get("title", "")),
                    "colorway": metadata.get("colorway", ""),
                    "price": metadata.get("price"),
                    "product_id": product_id
                }]
            )

            print(f"✅ 저장 완료: {product_id}")

            # GPU 메모리 정리 (optional)
            if device == "cuda":
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"❌ 오류 발생: {product_id} - {e}")


if __name__ == "__main__":
    main()
