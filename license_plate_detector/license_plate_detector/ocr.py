"""
ocr.py
------
OCR class: loads a frozen TensorFlow graph and recognises
individual character images extracted from a license plate.
"""

import cv2
import numpy as np
import tensorflow as tf


class OCR:
    """
    Optical Character Recognition using a pre-trained TensorFlow model.

    Parameters
    ----------
    modelFile : str
        Path to the frozen-graph protobuf (.pb) file.
    labelFile : str
        Path to the plain-text label file (one label per line).
    """

    def __init__(self, modelFile, labelFile):
        self.model_file = modelFile
        self.label_file = labelFile
        self.label = self._load_label(labelFile)
        self.graph = self._load_graph(modelFile)
        self.sess  = tf.compat.v1.Session(
            graph=self.graph,
            config=tf.compat.v1.ConfigProto())

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _load_graph(self, modelFile):
        """Read a frozen TF graph from a .pb file and return it."""
        graph      = tf.Graph()
        graph_def  = tf.compat.v1.GraphDef()
        with open(modelFile, "rb") as f:
            graph_def.ParseFromString(f.read())
        with graph.as_default():
            tf.import_graph_def(graph_def)
        return graph

    def _load_label(self, labelFile):
        """Return a list of label strings (one per line)."""
        labels = []
        for line in tf.io.gfile.GFile(labelFile).readlines():
            labels.append(line.rstrip())
        return labels

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def _convert_tensor(self, image, output_size):
        """
        Resize *image* to (*output_size* × *output_size*),
        normalise pixel values to [-0.5, 0.5], and
        return a 4-D numpy array ready for inference.
        """
        image = cv2.resize(image,
                           dsize=(output_size, output_size),
                           interpolation=cv2.INTER_CUBIC)
        arr   = np.asarray(image, dtype='float')
        arr   = cv2.normalize(arr, None, -0.5, 0.5, cv2.NORM_MINMAX)
        return np.expand_dims(arr, axis=0)   # shape: (1, H, W, C)

    def _label_image(self, tensor):
        """Run the graph on *tensor* and return the top-1 label string."""
        input_op  = self.graph.get_operation_by_name("import/input")
        output_op = self.graph.get_operation_by_name("import/final_result")

        results = self.sess.run(
            output_op.outputs[0],
            {input_op.outputs[0]: tensor})
        results = np.squeeze(results)
        top_idx = results.argsort()[-1]
        return self.label[top_idx]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def label_image_list(self, list_images, image_size_output):
        """
        Recognise a sequence of character images and concatenate them
        into a plate string.

        Parameters
        ----------
        list_images : list of numpy.ndarray
            Individual character images in left-to-right order.
        image_size_output : int
            Side length (pixels) to resize each character to before
            running inference.

        Returns
        -------
        plate : str
            Recognised plate string.
        length : int
            Number of characters recognised.
        """
        plate = ""
        for img in list_images:
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break
            tensor = self._convert_tensor(img, image_size_output)
            plate += self._label_image(tensor)
        return plate, len(plate)
