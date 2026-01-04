# Project : Basketball tracker

Tracks player, ball and line to create a simulated version of the match (the same thing Wimbledon did)
## Goals
- Use MLFLow to track models, hyperparameters and experiences results
- Use OpenCV for computer vision,  et la bibliotheqvideo display and preprocessing (box around players? or ROI). There are also Tracking filters using Kalmann

## Organisation of the project









## Features Ideas

As many people already worked on subject around sport detection(even if they did not create an infrastructure like me in their project). At the end of the project i have some ideas to add to make it original.

* Add smallball/bigball detection (includes height calculus)
* Heatmap of players
* shot detection
* strategy detection?
* shot prediction only by the player motion







## Sources
### data

- Making my own Dataset on Paris olympics games? Using Label Studio
    - [France USA full match](https://www.youtube.com/watch?v=uJs693eNfuQ&t=6067s)
    - [France Germany highlight edited](https://www.youtube.com/watch?v=IYOOjz_XHzc)
    - [serbia usa highlight edited](https://www.youtube.com/watch?v=ab4hz3Vu4dE)
    - [ LeBron James Highest-Scoring Game As A Laker 🔥 | NBA Classic Game ](https://www.youtube.com/watch?v=cRqEjm_OF1E)
    - [ Ultimate CHAMPIONSHIP Showdown | AS Monaco - Fenerbahce | EUROLEAGUE CLASSIC GAMES 2024-25 ](https://www.youtube.com/watch?v=JJXCv_gF-UA&list=PLXcjy-GNBj1zBySSkycq7yV_ab6orAP1A)
    - [ Best PLAYS That Defined the REGULAR Season 2024-25 ](https://www.youtube.com/watch?v=9LYTUCgR44w)
    - [ The Top 100 Plays of the 2024-25 NBA Season ](https://www.youtube.com/watch?v=umBzUhvS5gE)

I’m considering using existing datasets, but most are limited to a single match or competition, so camera angles and player positions vary. I won’t share the model parameters or any processed videos—only the results, which will be displayed as bounding boxes on a virtual court.

Thus -->
All video content used for annotation and model training was obtained from publicly available sources on YouTube. The videos are used solely for research, educational, and experimental purposes.

No original video frames or footage are redistributed. The results presented are transformed representations, showing bounding boxes on a virtual basketball court, which do not reveal the original video content.

- [apidis dataset](https://ispgroup.gitlab.io/code/apidis/)  --> First dataset found but old 
- [court detection](https://universe.roboflow.com/roboflow-jvuqo/basketball-court-detection-2)
- [jersey numbers](https://universe.roboflow.com/roboflow-jvuqo/basketball-jersey-numbers-ocr)
- [player detection](https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo)

### Sources and Inspirations

https://www.youtube.com/watch?v=yGQb9KkvQ1Q&list=LL&index=1&t=414s

https://github.com/HanaFEKI/AI\_BasketBall\_Analysis\_v1

https://github.com/abdullahtarek/basketball\_analysis

https://github.com/Darkmyter/Football-Players-Tracking

https://www.techspot.com/news/106337-australian-open-tennis-tournament-replaces-players-wii-sports.html


## Steps
### Labelling data

Use of label studio to label images
![alt text](images/labelling.png)

###  First model Training

Using MLFlow to train a YOLOv8 on 100 labelled images named active_yolo_v2

    ((basket_env) PS C:\Users\maxmo\Documents\Max\basket_tracking> mlflow ui --backend-store-uri "sqlite:///C:/Users/maxmo/Documents/Max/basket_tracking/runs/mlflow/mlflow.db" --default-artifact-root "C:/Users/maxmo/Documents/Max/basket_tracking/runs/mlflow/artifacts")

--> create baseline minimal:
| Metric               | Value             |
|----------------------|-----------------|
| metrics/precision_B_ | 0.8039487350655883 |
| metrics/recall_B_    | 0.573555777854043 |
| metrics/mAP50_B_     | 0.6435709971850065 |
| metrics/mAP50-95_B_  | 0.23409242971237326 |
| fitness              | 0.23409242971237326 |



 and another run name :

 ![alt text](images/confusion_active_yolo_v2.png)

 ![alt text](images/summary_active_yolo_v2.png)

 But classe ball, and corners are really bad so i will do active learning. It consist in use the unlabelled data remaining to enhance the model. The trained model will inference on images and we will select the ones where a ball is detected with low confidence to add these image to the dataset with a label. In the same occasion there is a chance it will also improve corner as it will expand the dataset size.

### Active Learning
I select image where ball is detected with a confidence between 0.15 and 0.40

I label these image manually and then add them to the dataset retain a model anf get the results in active_learning_yolo_v2_1 : 

 ![alt text](images/confusion_active_yolo_v2_1.png)

 ![alt text](images/summary_active_yolo_v2_1.png)


 

 I get good results on ball and corner and other classes but i also now detect things in the background where there is nothing. When background i predict player 0.44.

So i did it again on serbia usa game highlight -->

Model summary (fused): 72 layers, 3,007,403 parameters, 0 gradients, 8.1 GFLOPs
| Class          | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|----------------|-------:|----------:|----------:|------:|------:|----------:|
| all            | 137    | 1029      | 0.885     | 0.875 | 0.917 | 0.708     |
| ball           | 92     | 93        | 0.873     | 0.925 | 0.939 | 0.711     |
| center_circle  | 32     | 32        | 0.887     | 1.000 | 0.988 | 0.872     |
| corner1        | 22     | 22        | 0.873     | 0.864 | 0.885 | 0.569     |
| corner2        | 24     | 24        | 0.952     | 0.827 | 0.869 | 0.644     |
| corner3        | 11     | 11        | 0.729     | 0.818 | 0.864 | 0.636     |
| corner4        | 12     | 13        | 0.871     | 0.519 | 0.789 | 0.439     |
| ft_left        | 31     | 32        | 0.823     | 0.969 | 0.932 | 0.813     |
| ft_righ        | 30     | 31        | 0.967     | 0.959 | 0.989 | 0.838     |
| players        | 130    | 771       | 0.987     | 0.991 | 0.994 | 0.847     |


Added images from serbia vs greece 2024 olympic games highlight -->
Model summary (fused): 72 layers, 3,007,403 parameters, 0 gradients, 8.1 GFLOPs
| Class          | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|----------------|-------:|----------:|----------:|------:|------:|----------:|
| all            | 173    | 1356      | 0.906     | 0.908 | 0.944 | 0.730     |
| ball           | 122    | 123       | 0.915     | 0.911 | 0.930 | 0.705     |
| center_circle  | 41     | 42        | 0.907     | 1.000 | 0.989 | 0.908     |
| corner1        | 29     | 29        | 0.872     | 0.931 | 0.962 | 0.593     |
| corner2        | 29     | 29        | 0.848     | 0.966 | 0.957 | 0.669     |
| corner3        | 16     | 18        | 0.870     | 0.722 | 0.850 | 0.573     |
| corner4        | 15     | 16        | 0.913     | 0.688 | 0.846 | 0.500     |
| ft_left        | 44     | 46        | 0.907     | 0.978 | 0.983 | 0.882     |
| ft_righ        | 35     | 36        | 0.947     | 0.992 | 0.988 | 0.869     |
| players        | 165    | 1017      | 0.978     | 0.987 | 0.994 | 0.874     |

Speed: 0.2ms preprocess, 1.4ms inference, 0.0ms loss, 1.2ms postprocess per image



With edited video France vs JApan 2024 olympics

| Class          | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|----------------|-------:|----------:|----------:|------:|------:|----------:|
| all            | 216    | 1799      | 0.850     | 0.879 | 0.902 | 0.671     |
| ball           | 152    | 153       | 0.881     | 0.863 | 0.913 | 0.645     |
| center_circle  | 52     | 54        | 0.895     | 0.981 | 0.981 | 0.885     |
| corner1        | 46     | 47        | 0.759     | 0.851 | 0.874 | 0.483     |
| corner2        | 43     | 44        | 0.843     | 0.841 | 0.865 | 0.538     |
| corner3        | 21     | 23        | 0.779     | 0.767 | 0.830 | 0.583     |
| corner4        | 23     | 25        | 0.666     | 0.637 | 0.678 | 0.336     |
| ft_left        | 59     | 63        | 0.948     | 0.984 | 0.985 | 0.852     |
| ft_righ        | 49     | 50        | 0.908     | 1.000 | 0.995 | 0.864     |
| players        | 208    | 1340      | 0.974     | 0.989 | 0.992 | 0.857     |


With yolo11m -->
| Class          | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|----------------|-------:|----------:|----------:|------:|------:|----------:|
| all            | 216    | 1799      | 0.879     | 0.893 | 0.928 | 0.695     |
| ball           | 152    | 153       | 0.966     | 0.920 | 0.973 | 0.703     |
| center_circle  | 52     | 54        | 0.920     | 0.981 | 0.980 | 0.823     |
| corner1        | 46     | 47        | 0.845     | 0.928 | 0.914 | 0.497     |
| corner2        | 43     | 44        | 0.751     | 0.841 | 0.839 | 0.561     |
| corner3        | 21     | 23        | 0.777     | 0.756 | 0.891 | 0.667     |
| corner4        | 23     | 25        | 0.765     | 0.650 | 0.798 | 0.458     |
| ft_left        | 59     | 63        | 0.942     | 0.968 | 0.972 | 0.835     |
| ft_righ        | 49     | 50        | 0.962     | 1.000 | 0.995 | 0.841     |
| players        | 208    | 1340      | 0.982     | 0.993 | 0.992 | 0.868     |


#### Labelling rules
 
 Label each player even if not complete or behind another one. For group of players bbox of each player can superpose. For ft_line take frome one side of the line to the other. It's better to label a class without cutting the region.


### Class Creation

Creation of a class to create annotated videos using the model

### Dataset expand
Active learning on fiba images because bball are differents. 

## Results

![alt text](images/image.png)
![alt text](images/image-1.png)


## Author & Contact

author: Max Morales (maxxxmo)

contact: maxmorales@outlook.fr

LinkedIn: [/max-morales1/](https://www.linkedin.com/in/max-morales1/)



