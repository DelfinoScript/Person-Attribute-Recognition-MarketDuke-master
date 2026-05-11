import os
import json
import shutil
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import AgglomerativeClustering
from inference_module import get_attributes


######################################################################
# THIS FILE IS UNUSED IN THE FLASK APP - IT'S A SEPARATE SCRIPT TO GROUP IMAGES BY ATTRIBUTE SIMILARITY - IGNORE FOR NOW
######################################################################



######################################################################
# SETTINGS
######################################################################
#IMAGE_FOLDER = "dataset/Market-1501/bounding_box_train"   # <-- change to your folder of images
IMAGE_FOLDER = "test_sample"
OUTPUT_FOLDER = "Identities"      # main output directory
DATASET = "market"                # or "duke"
BACKBONE = "resnet50"
USE_ID = False
SIMILARITY_THRESHOLD = 0.05       # smaller = stricter grouping, larger = looser


######################################################################
# STEP 1: Collect attributes from all images
######################################################################
def collect_attributes(folder):
    """
    Runs attribute inference on every image in a folder.
    Returns list of (filename, attribute_dict).
    """
    results = []
    image_files = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    for i, img_path in enumerate(sorted(image_files)):
        print(f"[{i+1}/{len(image_files)}] Processing {os.path.basename(img_path)}...")
        try:
            attrs = get_attributes(img_path, dataset=DATASET, backbone=BACKBONE, use_id=USE_ID)
            results.append((img_path, attrs))
        except Exception as e:
            print(f"  ⚠️ Skipping {img_path}: {e}")
    return results


######################################################################
# STEP 2: Convert dicts to consistent vectors
######################################################################
def attributes_to_matrix(attr_list):
    """
    Convert list of (filename, attr_dict) to numpy matrix for similarity.
    """
    # Get consistent attribute order from label.json
    with open("./doc/label.json", "r") as f:
        label_list = json.load(f)[DATASET]

    filenames = []
    vectors = []

    for filename, attr_dict in attr_list:
        vec = [attr_dict.get(attr, 0) for attr in label_list]
        filenames.append(filename)
        vectors.append(vec)

    return filenames, np.array(vectors), label_list


######################################################################
# STEP 3: Compute similarity and cluster
######################################################################
def cluster_by_similarity(vectors, threshold=SIMILARITY_THRESHOLD):
    """
    Cluster images based on cosine similarity of attribute vectors.
    """
    # Convert cosine similarity to distance (1 - sim)
    distance_matrix = 1 - cosine_similarity(vectors)

    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=threshold
    )
    labels = clustering.fit_predict(distance_matrix)
    return labels


######################################################################
# STEP 4: Group results
######################################################################
def group_images(filenames, labels):
    """
    Group filenames by cluster label.
    """
    groups = {}
    for fname, label in zip(filenames, labels):
        groups.setdefault(f"ID{label+1}", []).append(fname)
    return groups


######################################################################
# STEP 5: Save groups to folders and JSON
######################################################################
def save_groups(groups, output_dir):
    """
    Save grouped images into folders like:
    Identities/
        ID1/
        ID2/
    """
    if os.path.exists(output_dir):
        print(f"🧹 Removing existing {output_dir}/ folder...")
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    for group_name, image_list in groups.items():
        group_dir = os.path.join(output_dir, group_name)
        os.makedirs(group_dir, exist_ok=True)

        for img_path in image_list:
            dest = os.path.join(group_dir, os.path.basename(img_path))
            shutil.copy2(img_path, dest)

    print(f"\n📂 Saved grouped images to: {output_dir}/")

    # Also save grouping info as JSON
    json_path = os.path.join(output_dir, "grouped_identities.json")
    with open(json_path, "w") as f:
        json.dump(groups, f, indent=2)
    print(f"💾 Saved JSON summary: {json_path}")


######################################################################
# MAIN EXECUTION
######################################################################
if __name__ == "__main__":
    print("🚀 Collecting attributes...")
    attr_results = collect_attributes(IMAGE_FOLDER)
    if not attr_results:
        print("❌ No images found.")
        exit()

    print("\n🔢 Converting attributes to vectors...")
    filenames, vectors, label_list = attributes_to_matrix(attr_results)

    print("\n🧮 Clustering based on attribute similarity...")
    labels = cluster_by_similarity(vectors)

    print("\n📦 Grouping images...")
    groups = group_images(filenames, labels)

    print("\n✅ Grouping Results:")
    for group, imgs in groups.items():
        print(f"\n{group} ({len(imgs)} images):")
        for img in imgs:
            print(f"  - {os.path.basename(img)}")

    print("\n💾 Saving results to folders...")
    save_groups(groups, OUTPUT_FOLDER)

######################################################################
# STEP 6: Create Identity Database JSON
######################################################################
    print("\n🧠 Building identity_database.json...")

    identity_db = {}
    for label, image_list in groups.items():
        # Find all vectors that belong to this group
        group_vectors = []
        group_attrs = []

        for img_path in image_list:
            idx = filenames.index(img_path)
            group_vectors.append(vectors[idx])
            group_attrs.append(attr_results[idx][1])  # attribute dict

        # Compute average vector across images
        avg_vector = np.mean(group_vectors, axis=0).tolist()

        # Use the first image’s attributes as representative (optional)
        sample_attrs = group_attrs[0] if group_attrs else {}

        identity_db[label] = {
            "vector": avg_vector,
            "images": image_list,
            "attributes": sample_attrs
        }

    # Save to identity_database.json
    with open("identity_database.json", "w") as f:
        json.dump(identity_db, f, indent=2)

    print("💾 Saved identity database → identity_database.json")

