# Face Recognition System - ML Service

A FastAPI-based microservice for facial recognition systems. This service provides face embedding generation and user recognition capabilities using deep learning models.

## 🚀 Features

- **Face Embedding Generation**: Extract facial embeddings from images using FaceNet model
- **User Recognition**: Match faces against stored embeddings in MongoDB database
- **Batch Processing**: Generate embeddings for multiple images simultaneously
- **RESTful API**: Easy-to-use HTTP endpoints for integration
- **Configurable Threshold**: Adjustable similarity threshold for face matching

## 🛠️ Technology Stack

- **FastAPI**: Modern, fast web framework for building APIs
- **DeepFace**: Deep learning facial recognition library powered by FaceNet
- **MongoDB**: NoSQL database for storing user embeddings
- **Pillow**: Image processing library
- **NumPy**: Numerical computing for embedding operations

## 📋 Prerequisites

- Python 3.8 or higher
- MongoDB instance
- Environment variables configured (see Configuration section)

## 🔧 Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ml-service
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the root directory with the following variables:
```env
MONGO_URL=mongodb://localhost:27017/
THRESHOLD=5.0
```

## ⚙️ Configuration

| Environment Variable | Description | Default |
|---------------------|-------------|---------|
| `MONGO_URL` | MongoDB connection string | Required |
| `THRESHOLD` | Face matching threshold (lower = stricter) | 5.0 |

## 🚀 Running the Service

Start the FastAPI server:
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

## 📡 API Endpoints

### 1. Generate Embeddings (Batch)

**Endpoint**: `POST /embeddings`

Generate face embeddings for multiple images.

**Request Body**:
```json
{
  "images": [
    "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
    "data:image/png;base64,iVBORw0KGgoAAAANS..."
  ]
}
```

**Response**:
```json
{
  "embeddings": [
    [0.123, -0.456, 0.789, ...],
    null
  ]
}
```

**Note**: Returns `null` for images where no face is detected.

### 2. Recognize User

**Endpoint**: `POST /recognize`

Identify a user by comparing their face against stored embeddings in the database.

**Request Body**:
```json
{
  "image": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
}
```

**Response (Match Found)**:
```json
{
  "matched_user_id": "507f1f77bcf86cd799439011",
  "confidence": 0.8234
}
```

**Response (No Match)**:
```json
{
  "matched_user_id": null,
  "confidence": 0,
  "error": "No face detected"
}
```

## 🗄️ Database Schema

The service expects a MongoDB collection named `users` with the following structure:

```javascript
{
  "_id": ObjectId("..."),
  "face_embeddings": [
    [0.123, -0.456, 0.789, ...],  // FaceNet embedding (128-dimensional)
    [0.234, -0.567, 0.890, ...]   // Multiple embeddings per user supported
  ],
  // ... other user fields
}
```

## 🔍 How It Works

1. **Face Detection**: The DeepFace library detects faces in the input image
2. **Embedding Extraction**: FaceNet model generates a 128-dimensional embedding vector
3. **Similarity Matching**: Euclidean distance is computed between input and stored embeddings
4. **Threshold Comparison**: If distance < THRESHOLD, user is recognized
5. **Confidence Score**: Calculated as `1 / (1 + distance)` for matched users

## 📊 Performance Considerations

- **Model**: FaceNet (accurate but relatively slower than mobile-optimized models)
- **Enforcement**: Face detection is enforced to prevent false matches
- **Distance Metric**: Euclidean distance for embedding comparison
- **Matching Strategy**: Compares against all stored embeddings per user (supports multiple face samples)

## 🐛 Troubleshooting

### No Face Detected Error
- Ensure the image contains a clear, frontal face
- Check lighting conditions
- Verify image quality and resolution

### Low Recognition Accuracy
- Adjust the `THRESHOLD` value in environment variables
- Collect more face samples per user (multiple embeddings)
- Ensure consistent lighting during enrollment and recognition

### MongoDB Connection Issues
- Verify `MONGO_URL` in `.env` file
- Ensure MongoDB service is running
- Check network connectivity

## 📝 API Documentation

Once the server is running, access the interactive API documentation at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## 🔐 Security Recommendations

- Use HTTPS in production
- Implement authentication/authorization middleware
- Sanitize and validate all inputs
- Use environment-specific configuration files
- Never commit `.env` files to version control

## 📄 License

This project is open-source and available for personal and commercial use.

## 👥 Contributing

Contributions are welcome! Please feel free to submit issues and enhancement requests.

## 📧 Support

For issues and questions, please open an issue in the repository.

---

**Note**: This service is part of a management system and is designed to work in conjunction with other microservices.
