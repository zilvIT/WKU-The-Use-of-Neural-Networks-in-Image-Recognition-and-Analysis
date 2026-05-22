import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from flask import Flask, request, jsonify, render_template
import uuid

# ====================== Configuration ======================
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "best_flower_model_final.pth"
IMG_SIZE = 224

# ====================== 官方字典映射（严格按你训练的数字顺序，102个，100%匹配） ======================
flower_dict = {
    "21": "fire lily", "3": "canterbury bells", "45": "bolero deep blue", "1": "pink primrose",
    "34": "mexican aster", "27": "prince of wales feathers", "7": "moon orchid", "16": "globe-flower",
    "25": "grape hyacinth", "26": "corn poppy", "79": "toad lily", "39": "siam tulip",
    "24": "red ginger", "67": "spring crocus", "35": "alpine sea holly", "32": "garden phlox",
    "10": "globe thistle", "6": "tiger lily", "93": "ball moss", "33": "love in the mist",
    "9": "monkshood", "102": "blackberry lily", "14": "spear thistle", "19": "balloon flower",
    "100": "blanket flower", "13": "king protea", "49": "oxeye daisy", "15": "yellow iris",
    "61": "cautleya spicata", "31": "carnation", "64": "silverbush", "68": "bearded iris",
    "63": "black-eyed susan", "69": "windflower", "62": "japanese anemone", "20": "giant white arum lily",
    "38": "great masterwort", "4": "sweet pea", "86": "tree mallow", "101": "trumpet creeper",
    "42": "daffodil", "22": "pincushion flower", "2": "hard-leaved pocket orchid", "54": "sunflower",
    "66": "osteospermum", "70": "tree poppy", "85": "desert-rose", "99": "bromelia", "87": "magnolia",
    "5": "english marigold", "92": "bee balm", "28": "stemless gentian", "97": "mallow", "57": "gaura",
    "40": "lenten rose", "47": "marigold", "59": "orange dahlia", "48": "buttercup", "55": "pelargonium",
    "36": "ruby-lipped cattleya", "91": "hippeastrum", "29": "artichoke", "71": "gazania", "90": "canna lily",
    "18": "peruvian lily", "98": "mexican petunia", "8": "bird of paradise", "30": "sweet william",
    "17": "purple coneflower", "52": "wild pansy", "84": "columbine", "12": "colt's foot", "11": "snapdragon",
    "96": "camellia", "23": "fritillary", "50": "common dandelion", "44": "poinsettia", "53": "primula",
    "72": "azalea", "65": "californian poppy", "80": "anthurium", "76": "morning glory", "37": "cape flower",
    "56": "bishop of llandaff", "60": "pink-yellow dahlia", "82": "clematis", "58": "geranium", "75": "thorn apple",
    "41": "barbeton daisy", "95": "bougainvillea", "43": "sword lily", "83": "hibiscus", "78": "lotus lotus",
    "88": "cyclamen", "94": "foxglove", "81": "frangipani", "74": "rose", "89": "watercress", "73": "water lily",
    "46": "wallflower", "77": "passion flower", "51": "petunia"
}

# 你训练时的class_names顺序（数字顺序，严格不变）
train_order = [
    '1', '10', '100', '101', '102', '11', '12', '13', '14', '15', '16', '17', '18', '19', '2',
    '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '3', '30', '31', '32', '33', '34',
    '35', '36', '37', '38', '39', '4', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49',
    '5', '50', '51', '52', '53', '54', '55', '56', '57', '58', '59', '6', '60', '61', '62', '63',
    '64', '65', '66', '67', '68', '69', '7', '70', '71', '72', '73', '74', '75', '76', '77', '78',
    '79', '8', '80', '81', '82', '83', '84', '85', '86', '87', '88', '89', '9', '90', '91', '92',
    '93', '94', '95', '96', '97', '98', '99'
]

# 严格按训练顺序映射花名，长度102，100%匹配模型
class_names = [flower_dict[num] for num in train_order]

# ====================== Image Preprocessing ======================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ====================== Load Trained Model ======================
def load_model():
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, len(class_names))
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

# ====================== Prediction Function ======================
def predict_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        top3_probs, top3_indices = torch.topk(probabilities, 3)
        
        results = []
        for i in range(3):
            idx = top3_indices[0][i].item()
            prob = top3_probs[0][i].item()
            results.append({
                "rank": i+1,
                "flower": class_names[idx],
                "confidence": f"{prob*100:.2f}%"
            })
    return results

# ====================== Web Routes ======================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    if file:
        filename = str(uuid.uuid4()) + os.path.splitext(file.filename)[1]
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        predictions = predict_image(file_path)
        
        return jsonify({
            "image_url": f"/static/uploads/{filename}",
            "predictions": predictions
        })

if __name__ == '__main__':
    app.run(debug=True)