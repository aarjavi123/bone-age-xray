# Bone Age From Hand X-Rays

A deep learning model that estimates a child's bone age from a hand X-ray. On X-rays it had never seen, it was off by **6.8 months** on average. Guessing the average age every time is off by 33.5.

![Test results: real vs guessed bone age, and average miss by age group](results.png)

## What it is

Doctors often check a child's bone age by comparing their hand X-ray to a reference book of example X-rays. It helps them see if a child's bones are early, late or on track, which can point to what to look into next. I trained a model to make that estimate from the X-ray.

## How I did it

I worked in Python in a Kaggle notebook with 12,611 hand X-rays, each labelled with a bone age and the child's sex.

1. **Explored the data.** Compared a baby's hand to a teenager's and charted the ages to find patterns and gaps an average would hide.
2. **Split it.** 80% for training, 10% to check progress, and 10% saved for one final test, with the same mix of ages and sexes in each.
3. **Set a score to beat.** Guessing the average age for every child.
4. **Prepared the images.** Added black borders to make each X-ray square, then shrank it to 256 x 256. Squishing them into squares would have distorted the bones.
5. **Trained the model.** ResNet-50, pretrained on everyday photos, with the child's sex as an extra input. 10 epochs in PyTorch.
6. **Tested it once** on the saved 10%.

## Results

| Bone age | Average miss | Test X-rays |
| --- | --- | --- |
| 0 to 5 years | 6.6 months | 102 |
| 5 to 10 years | 8.1 months | 423 |
| 10 to 15 years | 5.9 months | 668 |
| 15 to 20 years | 8.2 months | 69 |
| **All** | **6.8 months** | **1,262** |

Boys and girls came out the same, at 6.8 months each.

## What surprised me

Almost no girls in the data had a bone age of 9. The reference book (Greulich and Pyle) jumps from 8 years 10 months to 10 years, so doctors rounded to one or the other. My model learned from those labels, so it probably picked up the same habit.

## Is it looking at the right thing?

I covered up small parts of four X-rays, one per age group, to see what changed its guess. The wrist mattered most every time, and sometimes the fingers. Four images is only a first look, but it's a good sign it's using the bones and not the background.

## What it can't do

- It estimates bone age. It can't tell if a child is healthy or what condition they have.
- It's weaker on ages 15 to 20, where there wasn't much data, and on 5 to 10, which I haven't figured out yet.
- The labels are doctors' estimates, not exact measurements.
- It's a learning project, not a medical tool.

## What's next

- Find out why it struggles with ages 5 to 10
- See if I can shrink it to run on a Raspberry Pi

## Run it yourself

1. Open the notebook on [Kaggle](https://www.kaggle.com) and add the [RSNA Bone Age dataset](https://www.kaggle.com/datasets/kmader/rsna-bone-age).
2. Set the accelerator to GPU T4 x2 and turn the internet on.
3. Run all the cells.

## Data

RSNA Pediatric Bone Age Challenge (2017). The X-rays are not included in this repo. Please get them from the source and follow its terms.

Halabi SS, et al. The RSNA Pediatric Bone Age Machine Learning Challenge. *Radiology*. 2019;290(2):498-503. [doi:10.1148/radiol.2018180736](https://doi.org/10.1148/radiol.2018180736)
