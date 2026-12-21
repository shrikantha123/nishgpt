
from qdrant_client import QdrantClient

from settings import settings
from pathlib import Path
Settings = settings
def inspect_qdrant():


    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        location=settings.qdrant_location,
    )

    try:
        print("\n========== QDRANT INSPECTION ==========\n")

        # 1. Connection
        print("[1] CONNECTION")
        collections = client.get_collections()
        print("Connection: Successful")

        # 2. All collections
        print("\n[2] ALL COLLECTIONS")

        for collection in collections.collections:
            print("-", collection.name)

        # 3. Selected collection
        name = Settings.collection_name

        print(f"\n[3] SELECTED COLLECTION: {name}")

        if not client.collection_exists(name):
            print("Collection does not exist!")
            return

        info = client.get_collection(name)

        print("Status:", info.status)
        print("Points count:", info.points_count)

        # 4. Exact chunk count
        print("\n[4] TOTAL CHUNKS")

        count_result = client.count(
            collection_name=name,
            exact=True,
        )

        print("Total chunks stored:", count_result.count)

        # 5. Dense vector configuration
        print("\n[5] DENSE VECTOR CONFIGURATION")

        vectors = info.config.params.vectors

        if isinstance(vectors, dict):
            for vector_name, config in vectors.items():
                print("Vector name:", vector_name)
                print("Dimensions:", config.size)
                print("Distance:", config.distance)
        else:
            print("Dimensions:", vectors.size)
            print("Distance:", vectors.distance)

        # 6. Sparse vector configuration
        print("\n[6] SPARSE VECTOR CONFIGURATION")

        sparse_vectors = info.config.params.sparse_vectors

        if sparse_vectors:
            for vector_name, config in sparse_vectors.items():
                print("Vector name:", vector_name)
                print("Index:", config.index)
        else:
            print("No sparse vectors configured.")

        # 7. Payload schema
        print("\n[7] PAYLOAD SCHEMA")
        print(info.payload_schema)

        # 8. Inspect first 10 stored chunks
        print("\n[8] STORED CHUNKS")

        points, next_offset = client.scroll(
            collection_name=name,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )

        print("Sample chunks:", len(points))

        for index, point in enumerate(points, start=1):
            print(f"\nChunk {index}")
            print("ID:", point.id)
            print("Payload:", point.payload)

        print("\nMore chunks available:", next_offset is not None)

        print("\n========== INSPECTION COMPLETED ==========")

    except Exception as e:
        print("\nQDRANT INSPECTION FAILED")
        print("Error:", str(e))

    finally:
        client.close()

image_dir=Path("images")
def rename_images():
    for i,image in enumerate(image_dir.iterdir()):
        image.rename(image_dir / f"nishmitha_{i+1}.jpg")

if __name__ == "__main__":
    rename_images()
    



