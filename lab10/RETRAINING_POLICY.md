# Model Retraining Policy

## Baseline

- Model: TeacherCNN
- Dataset: Fashion-MNIST
- Precision: FP32
- Lab 8 baseline accuracy: 92.40%
- Regression accuracy: 92.70%
- Regression acceptance threshold: 90.40%

## Monitoring Rules

- Monitor normalized mean pixel intensity.
- Use the Kolmogorov-Smirnov two-sample test.
- Reference distribution: 1,000 training images.
- Monitoring window: 200 valid prediction requests.
- Drift alert threshold: p-value < 0.01.
- Perform daily checks using fresh production observations.

## Retraining Triggers

Initiate a retraining review when either condition is met:

1. Data drift is detected on three consecutive days.
2. Verified model accuracy drops by more than five
   percentage points from the Lab 8 baseline.

The accuracy-based retraining threshold is below 87.40%.

Accuracy must be measured using reliable ground-truth labels.
Prediction confidence alone is not a measure of accuracy.

## Retraining Procedure

1. Investigate the cause of the drift.
2. Verify data quality and preprocessing consistency.
3. Collect and label representative new samples.
4. Create versioned training and validation datasets.
5. Retrain or fine-tune the model.
6. Evaluate accuracy, latency and model size.
7. Run all automated regression and API tests.
8. Approve and deploy the validated model.
9. Keep the previous checkpoint for rollback.
10. Continue monitoring after deployment.

## Experimental Evidence

The controlled drift simulation produced:

- Normal input accuracy: 93.00%
- Shifted input accuracy: 64.50%
- Accuracy degradation: 28.50 percentage points
- Normal KS p-value: 0.894343
- Shifted KS p-value: 3.969929e-160

The simulated accuracy degradation exceeds the retraining
trigger threshold and demonstrates why monitoring is important.

## Limitations

This laboratory implements manual drift evaluation and
a documented retraining policy.

Automatic daily scheduling, production label collection
and automatic retraining are not implemented.

The simulated drift is experimental evidence, not an actual
three-day production drift event.
