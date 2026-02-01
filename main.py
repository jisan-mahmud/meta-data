from pathlib import Path
from groq import Groq
from decouple import config
from PIL import Image
import json
import sys
import csv
import base64


# ==========================
# CONFIG
# ==========================
CONVERT_TO_JPG = True

SUPPORTED_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".eps"
]

IMAGE_FOLDER = Path("images")
CSV_OUTPUT_FILE = Path("metadata.csv")



client = Groq(api_key=config("GROQ_API_KEY"))


all_metadata = []



def convert_to_jpg(image_path: Path) -> Path:
    ext = image_path.suffix.lower()

    if ext in [".jpg", ".jpeg"]:
        return image_path

    jpg_path = image_path.with_suffix(".jpg")

    if jpg_path.exists():
        return jpg_path

    try:
        if ext == ".eps":
            with Image.open(image_path) as img:
                img.load(scale=2)
                img = img.convert("RGB")
                img.save(jpg_path, "JPEG", quality=95)
            return jpg_path

        with Image.open(image_path) as img:
            img = img.convert("RGB")
            img.save(jpg_path, "JPEG", quality=95)

        return jpg_path

    except Exception as e:
        print(f"Failed to convert {image_path.name}: {e}")
        return image_path


def extract_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass

    return {"title": "", "tags": []}



def generate_metadata(image_path: Path) -> str:
    # Get filename without extension for better context
    filename = image_path.stem
    
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "system",
                "content": "You are a metadata generator. Create meaningful titles, descriptions, and tags based on image filenames. Output ONLY valid JSON."
            },
            {
                "role": "user",
                "content": f"""Generate metadata for an image named: "{filename}"

ou are a professional Adobe Stock contributor. Analyze the filename of the image and generate the following:

1. A descriptive, SEO-friendly **title** suitable for Adobe Stock. Remove underscores, dashes, and numbers if possible [lenght 15-20 word].
2. A **list of 25–30 highly relevant tags/keywords** for Adobe Stock. Include variations, colors, moods, and related concepts.

Return JSON:
{{
  "title": "descriptive title here",
  "tags": ["tag1", "tag2", "tag3"]
}}"""
            }
        ],
        temperature=0.7
    )

    return response.choices[0].message.content.strip()


def process_file(file_path: Path):
    print(f"\nProcessing: {file_path.name}")

    if CONVERT_TO_JPG:
        file_path = convert_to_jpg(file_path)
        print(f"Using JPG: {file_path.name}")

    raw_output = generate_metadata(file_path)
    print("Raw Groq output:", raw_output)

    metadata = extract_json(raw_output)
    print("Parsed Metadata:", metadata)

    all_metadata.append({
        "filename": file_path.name,
        "title": metadata.get("title", ""),
        "tags": ", ".join(metadata.get("tags", []))
    })


def save_csv():
    if not all_metadata:
        print("No metadata to save")
        return

    with CSV_OUTPUT_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["filename", "title", "tags"]
        )
        writer.writeheader()
        writer.writerows(all_metadata)

    print(f"\nCSV saved: {CSV_OUTPUT_FILE}")



def main():
    if not IMAGE_FOLDER.exists():
        print("'images' folder not found")
        sys.exit(1)

    for file in IMAGE_FOLDER.iterdir():
        if file.is_file() and file.suffix.lower() in SUPPORTED_EXTENSIONS:
            process_file(file)

    save_csv()
    print(all_metadata)


if __name__ == "__main__":
    main()
