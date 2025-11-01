# A rough AlexNet Implementation
In reality my starting point was trying to implement AlexNet on CIFAR 10 data and then when I came across concepts/methods that weren't in the original paper, I added them to improve performance

Notes:
- I tried to use the exact same model as in the paper but quickly found out that it was maybe a little overkill for the CIFAR10 images
- I've added some stuff that has come out since the release of the paper like
    - BatchNorm
    - MixUp
    - Global Average Pooling