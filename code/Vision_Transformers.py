import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class TransformerEncoderLayer(layers.Layer):
    def __init__(self, d_model, num_heads, mlp_dim):
        super(TransformerEncoderLayer, self).__init__()
        self.attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model)
        self.ffn = keras.Sequential([
            layers.Dense(mlp_dim, activation='relu'),
            layers.Dense(d_model)
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(0.1)
        self.dropout2 = layers.Dropout(0.1)

    def call(self, x):
        attn_output = self.attention(x, x)
        x = self.layernorm1(x + self.dropout1(attn_output))
        ffn_output = self.ffn(x)
        return self.layernorm2(x + self.dropout2(ffn_output))

class VisionTransformer(keras.Model):
    def __init__(self, image_size=256, patch_size=8, num_classes=11, d_model=8, num_heads=8, mlp_dim=4, num_layers=8):
        super(VisionTransformer, self).__init__()
        self.patch_size = patch_size  # Store patch_size as an instance variable
        self.d_model = d_model
        
        # Embedding layer for patches
        self.patch_projection = layers.Dense(d_model)
        
        # Positional embeddings
        self.position_embedding = self.add_weight(
            "position_embedding", shape=[(image_size // patch_size) ** 2, d_model]
        )
        
        # Transformer encoder layers
        self.transformer_layers = [
            TransformerEncoderLayer(d_model, num_heads, mlp_dim)
            for _ in range(num_layers)
        ]
        
        # MLP heads for classification and bounding box prediction
        self.class_head = layers.Dense(41*num_classes, activation='softmax', name='class_output')  # Class probabilities
        self.bbox_head = layers.Dense(41*4, name='bbox_output')  # Bounding box coordinates (x, y, width, height)

    def extract_patches(self, images):
        batch_size = tf.shape(images)[0]
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding='VALID'
        )
        
        # Calculate number of patches based on image size and patch size
        num_patches = (images.shape[1] // self.patch_size) * (images.shape[2] // self.patch_size)
        patch_dim = self.patch_size * self.patch_size * images.shape[-1]  # Height * Width * Channels
        
        # Reshape patches
        patches = tf.reshape(patches, [batch_size, num_patches, patch_dim])
        return patches



    
    def call(self, inputs):
        # Step 1: Extract patches and apply embedding
        patches = self.extract_patches(inputs)
        x = self.patch_projection(patches)
        x += self.position_embedding
        
        # Step 2: Pass through Transformer layers
        for layer in self.transformer_layers:
            x = layer(x)
        
        # Step 3: Use Global Average Pooling to reduce dimensions
        x = layers.GlobalAveragePooling1D()(x)  # This will reduce the output shape to (batch_size, d_model)
        
        # Step 4: Class and Bounding Box heads
        class_output = self.class_head(x)  # Shape: (batch_size, num_classes)
        bbox_output = self.bbox_head(x)    # Shape: (batch_size, 4)
        # print(bbox_output)
        # print(class_output)
        # # Reshape the outputs to the desired shape
        class_output = tf.reshape(class_output, (-1,41, 11))  # Shape: (batch_size, 4)
        bbox_output = tf.reshape(bbox_output, (-1,41, 4))    # Shape: (batch_size, 4)
        # print(bbox_output)
        # print(class_output)
        return {'class_output': class_output, 'bbox_output': bbox_output}

    
def Train(X_train,y_train_class,y_train_bbox):


    image_shape = (256, 256, 3)
    num_classes = 11
    
    # Initialize model
    model = VisionTransformer(
        image_size=image_shape[0],
        patch_size=8,
        num_classes=num_classes,
        d_model=8,
        num_heads=4,
        mlp_dim=4,
        num_layers=6
    )
    
    
    
    model.compile(optimizer='adam',
                  loss={'class_output': 'categorical_crossentropy', 
                        'bbox_output': 'mean_squared_error'},
                  metrics={'class_output': 'accuracy'})
    # model.summary()
    
    model.fit(X_train, 
                        {'class_output': y_train_class, 'bbox_output': y_train_bbox}, 
                        epochs=100, 
                        batch_size=16,verbose=False)

    return model



def Test():
    model = keras.models.load_model('Features/vision_transformer_model')

    return model

def Test1(X_test):
    model = keras.models.load_model('Features/vision_transformer_model')
    pred =model.predict(X_test)
    return pred