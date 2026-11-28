## Dataset

The datasets used in our experiments are all publicly available. You can download or load them using the HuggingFace `datasets` library or through the links below.

### CommonsenseQA (CSQA)

- **Download:** https://huggingface.co/datasets/tau/commonsense_qa

- **Description:** A multiple-choice question answering dataset that requires reasoning over commonsense knowledge. Each question has five answer options with only one correct.

- **Task Type:** Multiple-Choice QA

### Stanford Sentiment Treebank (SST-2)

- **Download:** https://huggingface.co/datasets/glue/viewer/sst2

- **Description:** Binary sentiment classification from movie reviews, widely used for sentence-level sentiment analysis.

- **Task Type:** Sentiment Classification

### AG News

- **Download:** https://huggingface.co/datasets/fancyzhx/ag_news

- **Description:** Four-class news topic classification dataset: World, Sports, Business, Sci/Tech.

- **Task Type:** Topic Classification

### IMDB
- **Download:**  https://huggingface.co/datasets/stanfordnlp/imdb

- **Description:** Binary sentiment classification on movie reviews.

- **Task Type:** Sentiment Classification

### Drug Review Dataset
- **Download:** https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com

- **Description:**  A dataset containing patient drug reviews, with numeric ratings for effectiveness, side effects, and satisfaction. In our setting, we formulate it as a regression task to predict the numeric rating.

- **Task Type:** Text Regression