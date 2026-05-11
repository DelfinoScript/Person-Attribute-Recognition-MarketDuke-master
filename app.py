import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from image_attribute_matching import collect_attributes_image, collect_attributes_directory, compute_cosine_similarity, human_readable_attributes, compute_cosine_similarity_user_selection, compute_euclidean_similarity # your attribute model

app = Flask(__name__)
CORS(app)


# Dataset Folder
IMAGE_FOLDER = "testing_images"
#IMAGE_FOLDER = "dataset/Market-1501/bounding_box_train"

# Global load (runs once)
model_data = collect_attributes_directory(IMAGE_FOLDER) # Preload attributes for all images in the dataset folder

# Number of matches to return
TOP_K = 5

# Folder where uploaded images will be saved
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/similarity_ranking", methods=["POST"])
def similarity_ranking():

    # Check if an image file was uploaded
    if "image" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    

    img = request.files["image"]

    if img.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    
    # Save uploaded image
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], img.filename)
    img.save(filepath)

    # COllect attributes from the uploaded image and the directory
    test_image_results = collect_attributes_image(filepath) # Collect attributes for test image
    readable_attributes = human_readable_attributes(filepath) # Get human-readable attributes for test image
    #directory_results = collect_attributes_directory(IMAGE_FOLDER) # Collect attributes for image folder
    directory_results = model_data # Use preloaded attributes for image folder
    #similarity_ranking = compute_cosine_similarity(test_image_results, directory_results, test_image_key=os.path.basename(filepath)) # Compute cosine similarity
    similarity_ranking = compute_euclidean_similarity(test_image_results, directory_results, test_image_key=os.path.basename(filepath)) # Compute cosine similarity

    # Get top K matches
    top_matches = similarity_ranking.items()
    top_matches = sorted(top_matches, key=lambda x: x[1], reverse=True)[:TOP_K]

    # Build response
    response = {
        "query_image": {
            "filename": img.filename,
            "url": f"http://127.0.0.1:5000/uploads/{img.filename}",
            "attributes": readable_attributes
        },
        "results": []
    }

    # Add top matches to response
    for filename, score in top_matches:
        response["results"].append({
            "filename": filename,
            "similarity_score": float(score),
            "url": f"http://127.0.0.1:5000/dataset/{filename}"
        })


    return jsonify(response)


@app.route('/user_selection', methods=['POST'])
def user_selection():
    data = request.get_json()

    if not data or "vector" not in data:
        return jsonify({"error": "No vector provided"}), 400
    
    user_vector = data["vector"]

    #directory_results = collect_attributes_directory(IMAGE_FOLDER) # Collect attributes for image folder
    directory_results = model_data # Use preloaded attributes for image folder
    similarity_ranking = compute_cosine_similarity_user_selection(user_vector, directory_results) # Compute cosine similarity
    # Get top K matches
    top_matches = similarity_ranking.items()
    top_matches = sorted(top_matches, key=lambda x: x[1], reverse=True)[:TOP_K]
    # Build response
    response = {
        "results": []
    }
    for filename, score in top_matches:
        response["results"].append({
            "filename": filename,
            "similarity_score": float(score),
            "url": f"http://127.0.0.1:5000/dataset/{filename}"
        })
    return jsonify(response)



@app.route("/dataset/<filename>")
def serve_dataset_image(filename):
    return send_from_directory(IMAGE_FOLDER, filename)   

# Serve uploaded image files
@app.route("/uploads/<filename>")
def serve_uploaded_image(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)




# Start the Flask app
if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)




