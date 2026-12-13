import logging
from eduquest.config import Settings
from eduquest.llm import make_provider
if __name__=='__main__':
    logging.basicConfig(level=logging.INFO)
    print(make_provider(Settings().validate()).generate('Reply with the single word READY.'))
