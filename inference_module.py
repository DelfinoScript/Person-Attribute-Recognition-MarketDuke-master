import os
import json
import torch
from PIL import Image
from torchvision import transforms as T
from net import get_model


######################################################################
# SETTINGS
######################################################################
DATASET_DICT = {
    'market': 'Market-1501',
    'duke': 'DukeMTMC-reID',
}
NUM_CLS_DICT = {'market': 30, 'duke': 23}
NUM_IDS_DICT = {'market': 751, 'duke': 702}

TRANSFORMS = T.Compose([
    T.Resize(size=(288, 144)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


######################################################################
# MODEL LOADING (with cache)
######################################################################
_model_cache = {}

def load_model(dataset='market', backbone='resnet50', use_id=False):
    """
    Load and cache the trained model for faster repeated inference.
    """
    global _model_cache
    model_key = f"{dataset}_{backbone}_{'id' if use_id else 'noid'}"
    if model_key in _model_cache:
        return _model_cache[model_key]

    assert dataset in ['market', 'duke']
    assert backbone in ['resnet50', 'resnet34', 'resnet18', 'densenet121']

    model_name = f"{backbone}_nfc_id" if use_id else f"{backbone}_nfc"
    num_label, num_id = NUM_CLS_DICT[dataset], NUM_IDS_DICT[dataset]

    model = get_model(model_name, num_label, use_id=use_id, num_id=num_id)
    save_path = os.path.join('./checkpoints', dataset, model_name, 'net_last.pth')

    if not os.path.exists(save_path):
        raise FileNotFoundError(f"Model checkpoint not found: {save_path}")

    model.load_state_dict(torch.load(save_path, map_location=torch.device('cpu')))
    model.eval()

    _model_cache[model_key] = model
    return model


######################################################################
# IMAGE PREPROCESSING
######################################################################
def load_image(path):
    """
    Load and preprocess an image for model input.
    """
    img = Image.open(path).convert('RGB')
    img = TRANSFORMS(img).unsqueeze(0)
    return img


######################################################################
# ATTRIBUTE DECODER (FIXED AND VERIFIED)
######################################################################
class PredictDecoder:
    """
    Decodes the model's output tensor into readable attributes.
    Ensures same behavior as the original inference.py script.
    """

    def __init__(self, dataset):
        with open('./doc/label.json', 'r') as f:
            self.label_list = json.load(f)[dataset]
        with open('./doc/attribute.json', 'r') as f:
            self.attribute_dict = json.load(f)[dataset]
        self.num_label = len(self.label_list)

    def decode(self, pred):
        """
        Convert model predictions into {label_key: 0/1} dict.
        """
        pred = pred.squeeze(0).int().tolist()
        results = {}
        for idx, label_key in enumerate(self.label_list):
            attr_name, choices = self.attribute_dict[label_key]
            results[label_key] = int(pred[idx])
        return results

    def pretty_print(self, pred):
        pretty_attrs = {}
        """
        Print attributes in the same human-readable format
        as the original inference.py output.
        """
        pred = pred.squeeze(0).int().tolist()
        for idx, label_key in enumerate(self.label_list):
            attr_name, choices = self.attribute_dict[label_key]
            choice_value = choices[pred[idx]] if pred[idx] < len(choices) else None
            if choice_value:
                #print(f"{attr_name}: {choice_value}")
                pretty_attrs[attr_name] = choice_value
        return pretty_attrs
            



######################################################################
# MAIN FUNCTION: get_attributes()
######################################################################
def get_attributes(image_path, dataset='market', backbone='resnet50', use_id=False, pretty=False):
    """
    Runs inference on a single image and returns attribute predictions.
    
    Parameters:
        image_path (str): Path to the image file.
        dataset (str): 'market' or 'duke'.
        backbone (str): Model backbone.
        use_id (bool): Whether to use ID loss version of model.
        pretty (bool): If True, also prints human-readable results.

    Returns:
        dict: {attribute_name: binary_value}
    """
    model = load_model(dataset, backbone, use_id)
    img = load_image(image_path)

    with torch.no_grad():
        out = model(img) if not use_id else model(img)[0]

    pred = torch.gt(out, torch.ones_like(out) / 2)  # threshold = 0.5

    decoder = PredictDecoder(dataset)

    if pretty:
        pretty_attrs = decoder.pretty_print(pred)
        return pretty_attrs

    attributes = decoder.decode(pred)
    return attributes


######################################################################
# OPTIONAL TEST BLOCK
######################################################################
if __name__ == "__main__":
    test_img = "test_sample/test_market.jpg"  # <-- replace with an actual image path
    attrs = get_attributes(test_img, dataset='market', pretty=True)
    print("\nRaw attribute dict:")
    print(json.dumps(attrs, indent=2))
