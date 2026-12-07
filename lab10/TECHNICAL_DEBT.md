# Hidden Technical Debt in Machine Learning Systems

## 1. Training-Serving Skew

### Description

The model depends on consistent preprocessing during
training and inference.

The training pipeline uses 28x28 grayscale images
normalized to the range [-1, 1].

The REST API expects clients to provide already
normalized images.

### Risk

If a client uses a different normalization method,
the model may produce incorrect predictions even
when the API returns HTTP 200.

### Mitigation

- Maintain a shared preprocessing pipeline.
- Document and version the input schema.
- Validate input shape, type and range.
- Add preprocessing unit tests.
- Run accuracy regression tests on every code change.

### Current Implementation

The API validates image dimensions and pixel values.
Five preprocessing tests verify the tensor properties.

However, valid numeric ranges cannot guarantee that
the client used the correct normalization procedure.

## 2. Data Dependencies and Distribution Drift

### Description

The model depends on the statistical properties
of its training dataset.

Changes in image brightness, contrast or input sources
may reduce model performance over time.

### Experimental Evidence

The brightness-shift experiment reduced accuracy
from 93.00% to 64.50%, a decrease of 28.50 percentage
points.

The KS drift detector successfully generated an alert.

### Mitigation

- Maintain a versioned training reference distribution.
- Monitor incoming data continuously in production.
- Record prediction confidence and input statistics.
- Investigate significant distribution changes.
- Follow the defined retraining policy.

### Current Limitations

Monitoring only the mean pixel intensity cannot detect
every possible type of drift.

Production systems should monitor additional features,
collect reliable labels and automate periodic evaluation.

## Conclusion

A successful model requires more than high accuracy.

Testing, monitoring, consistent preprocessing,
version control and maintenance are necessary
throughout the machine learning lifecycle.
