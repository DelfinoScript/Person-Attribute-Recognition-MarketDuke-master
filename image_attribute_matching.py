from inference_module import get_attributes
import json
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import AgglomerativeClustering

######################################################################
# SETTINGS
######################################################################
IMAGE_FOLDER = "testing_images" # <-- change to folder of images
TEST_IMAGE = "testing_images/frank1.jpg"  # <--  Test image path
#TEST_IMAGE = "test_sample/test_market.jpg"
#IMAGE_FOLDER = "dataset/Market-1501/bounding_box_train"
#TEST_IMAGE = "dataset/Market-1501/bounding_box_train/0028_c3s1_002026_02.jpg"
DATASET = "market"
# IMAGE_FOLDER = "dataset/Market-1501/bounding_box_test"




######################################################################
# Single Image Test
######################################################################
def single_image_test():
    test_img = "test_sample/test_market.jpg"  # <-- replace with an actual image path
    attrs = get_attributes(test_img, dataset='market', pretty=False)    # Call inference function on image. Pretty=Human-readable print
    print(attrs)
    for attribute in attrs:
        print(attrs[attribute])
    print("\nRaw attribute dict:")
    print(json.dumps(attrs, indent=2))


######################################################################
# Collect Attributes Single Image
######################################################################
def collect_attributes_image(image_path):
    """
    Runs attribute inference on a single image.
    Returns dictionary of {file_path:attribute_vectors}.
    """
    attrs = get_attributes(image_path, dataset='market', pretty=False) # Call inference function on image
    print(f"Attributes for {image_path}: {attrs}") # Print attributes for debugging
    attr_vectors = [] # Initialize empty list to store attribute vectors
    for attribute in attrs: # Loop through attributes and append to list
        attr_vectors.append(attrs[attribute])
    return {os.path.basename(image_path): attr_vectors} # Return dictionary of image filename and its attributes





######################################################################
# Image Folder Loop Test
######################################################################
def collect_attributes_directory(folder):
    """
    Runs attribute inference on every image in a folder.
    Returns dictionary of {file_path:attribute_vectors}.
    """
    results = []
    image_files = {}

    #Loop through folder and run inference on each image
    for image_file in os.listdir(folder):
        if image_file.lower().endswith((".jpg", ".jpeg", ".png")): # Check for valid image file extensions
            image_path = folder + "/" + image_file # Store image path in variable
            attrs = get_attributes(image_path, dataset='market', pretty=False) # Call inference function on image
            attr_vectors = [] # Initialize empty list to store attribute vectors
            for attribute in attrs: # Loop through attributes and append to list
                attr_vectors.append(attrs[attribute])
            image_files[image_file] = attr_vectors # Store attributes in dictionary with filename as key

    return image_files # Return dictionary of image filenames and their attributes


######################################################################
# Cosine Similarity
######################################################################
def compute_cosine_similarity(test_image_results, directory_results, test_image_key):
    master_vector = test_image_results[test_image_key] # Get attribute vector of test image
    similarity_scores = {} # Initialize empty dictionary to store similarity scores
    for image_file in directory_results: # Loop through directory results
        compare_vector = directory_results[image_file] # Get attribute vector of current image
        cosine_sim = cosine_similarity([master_vector], [compare_vector]) # Compute cosine similarity
        #print(f"Cosine similarity between {TEST_IMAGE} and {image_file}: {cosine_sim[0][0]}") # Print cosine similarity
        similarity_scores[image_file] = cosine_sim[0][0] # Store similarity score in dictionary
    
    output = dict(sorted(similarity_scores.items(), key=lambda item: item[1], reverse=True)) # Sort similarity scores in descending order
    #print(output) # Print similarity scores dictionary
    return output

######################################################################
# Euclidean Similarity Euclidean measures how far apart two points are.
######################################################################
def compute_euclidean_similarity(test_image_results, directory_results, test_image_key):
    master_vector = test_image_results[test_image_key] # Get attribute vector of test image
    similarity_scores = {} # Initialize empty dictionary to store similarity scores
    for image_file in directory_results: # Loop through directory results
        compare_vector = directory_results[image_file] # Get attribute vector of current image
        euclidean_dist = np.linalg.norm(np.array(master_vector) - np.array(compare_vector)) # Compute euclidean distance
        similarity_scores[image_file] = 1 / (1 + euclidean_dist) # Convert distance to similarity score
    
    output = dict(sorted(similarity_scores.items(), key=lambda item: item[1], reverse=True)) # Sort similarity scores in descending order
    return output


#Version of cosine similarity that takes only test image vector with no image key (for user selection)
def compute_cosine_similarity_user_selection(user_selection_vector, directory_results):
    similarity_scores = {} # Initialize empty dictionary to store similarity scores
    for image_file in directory_results: # Loop through directory results
        compare_vector = directory_results[image_file] # Get attribute vector of current image
        cosine_sim = cosine_similarity([user_selection_vector], [compare_vector]) # Compute cosine similarity
        similarity_scores[image_file] = cosine_sim[0][0] # Store similarity score in dictionary
    
    output = dict(sorted(similarity_scores.items(), key=lambda item: item[1], reverse=True)) # Sort similarity scores in descending order
    return output


######################################################################
# Human Readable Attribute Print 
######################################################################
def human_readable_attributes(image_path):
    """
    Decodes attribute dictionary into human-readable format.
    Attribute dict is in format {attribute_name: binary value(1 = attribute)}.
    """
    readable_attrs = get_attributes(image_path, dataset='market', pretty=True)
    return readable_attrs

        
######################################################################
# Jaccard Similarity - WIP
######################################################################
def compute_jaccard_similarity(test_image_results, directory_results):
    master_vector = test_image_results[TEST_IMAGE] # Get attribute vector of test image
    jaccard_scores = {} # Initialize empty dictionary to store jaccard scores
    for image_file in directory_results: # Loop through directory results
        compare_vector = directory_results[image_file] # Get attribute vector of current image
        return


def main():
    test_image_results = collect_attributes_image(TEST_IMAGE) # Collect attributes for test image
    print(f"Test Image Attributes: {test_image_results}")
    directory_results = collect_attributes_directory(IMAGE_FOLDER) # Collect attributes for image folder
    similarity_ranking = compute_cosine_similarity(test_image_results, directory_results, test_image_key=os.path.basename(TEST_IMAGE)) # Compute cosine similarity between test image and folder images
    print(f"Attribute Similarity Results: {similarity_ranking}")

    print("\n")
    print(f"Similarity Ranking: {TEST_IMAGE}")
    for key in similarity_ranking:
        print(f"{key}: {similarity_ranking[key]}")


if __name__ == "__main__":
    main()
    #single_image_test()
    #single_image_test()



#test_image_results = collect_attributes_image(TEST_IMAGE)
#directory_results = collect_attributes_directory(IMAGE_FOLDER)

#similarity_ranking = compute_cosine_similarity(test_image_results, directory_results)

#for key in directory_results: print(directory_results[key])
#print(test_image_results[TEST_IMAGE])

#single_image_test()