from flask import Flask, render_template

app = Flask(__name__)

# Sample product data
products = [
    {"id": 1, "name": "Prodotto A", "price": 19.99},
    {"id": 2, "name": "Prodotto B", "price": 29.99},
    {"id": 3, "name": "Prodotto C", "price": 39.99},
]

@app.route("/")
def index():
    """Homepage with basic information."""
    return render_template("index.html")

@app.route("/products")
def list_products():
    """Display the list of products."""
    return render_template("products.html", products=products)

if __name__ == "__main__":
    app.run(debug=True)
