from flask import Flask, render_template, request, redirect, url_for, session
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import os

app = Flask(__name__)
app.secret_key = 'your_secret_key'


with open("cnn_model1.json", "r") as json_file:
    loaded_model_json = json_file.read()
loaded_model = tf.keras.models.model_from_json(loaded_model_json)
loaded_model.load_weights("cnn_model1.h5")


users = {}


suggestions = {
    "Arborio": (
        "🌾 Arborio Rice Soil Recommendation.\n"
        "• Prefers fertile clay or clay-loam soils with good water retention.\n"
        "• Maintain high organic matter for better grain quality.\n"
        "• Apply Nitrogen in split doses to support grain filling."
    ),

    "Basmati": (
        "🌾 Basmati Rice Soil Recommendation.\n"
        "• Best suited for well-drained loamy soils.\n"
        "• Avoid excessive nitrogen to preserve aroma.\n"
        "• Apply balanced NPK with adequate Zinc supplementation."
    ),

    "Ipsala": (
        "🌾 Ipsala Rice Soil Recommendation.\n"
        "• Performs well in fertile alluvial soils.\n"
        "• Maintain proper soil moisture throughout growth.\n"
        "• Use organic manure along with recommended phosphorus levels."
    ),

    "Jasmine": (
        "🌾 Jasmine Rice Soil Recommendation.\n"
        "• Requires slightly acidic to neutral loamy soils.\n"
        "• Ensure sufficient potassium for aroma and grain strength.\n"
        "• Improve soil fertility using compost or green manure."
    ),

    "Karacadag": (
        "🌾 Karacadag Rice Soil Recommendation.\n"
        "• Thrives in volcanic, mineral-rich soils.\n"
        "• Moderate nitrogen application improves yield without lodging.\n"
        "• Maintain soil organic carbon for sustained fertility."
    )
}


@app.route('/', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in users:
            return "User already exists. Please sign in."
        users[username] = password
        return redirect(url_for('signin'))
    return render_template('signup.html')

@app.route('/signup')
def signup_alias():
    return redirect(url_for('signup'))

@app.route('/signin', methods=['GET', 'POST'])
def signin():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in users and users[username] == password:
            session['username'] = username
            return redirect(url_for('home'))
        else:
            return "Invalid credentials. Please try again."
    return render_template('signin.html')

@app.route('/home')
def home():
    if 'username' not in session:
        return redirect(url_for('signin'))
    return render_template('home.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('signin'))

@app.route('/detection', methods=['GET', 'POST'])
def detection():
    if 'username' not in session:
        return redirect(url_for('signin'))

    predicted_class = None
    suggestion_text = None
    image_path = None

    if request.method == 'POST':
        image_file = request.files['image']
        image_path = os.path.join('static', image_file.filename)
        image_file.save(image_path)

        test_image = image.load_img(image_path, target_size=(150, 150))
        test_image_array = image.img_to_array(test_image) / 255.0
        test_image_array = np.expand_dims(test_image_array, axis=0)

        predictions = loaded_model.predict(test_image_array)
        pred_label = np.argmax(predictions, axis=1)

        class_names = ['Arborio','Basmati','Ipsala','Jasmine','Karacadag']

        predicted_class = class_names[pred_label[0]]
        suggestion_text = suggestions.get(predicted_class, "No suggestion available.")

    return render_template(
        'detection.html',
        predicted_class=predicted_class,
        suggestion_text=suggestion_text,
        image_path=image_path
    )

if __name__ == '__main__':
    app.run()
