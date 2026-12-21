class Orchestrator:
    def __init__(self,vectorestore,db,llm):
        self.vectorestore = vectorestore
        self.db = db
        self.llm = llm

    async def run_chtbot(self,query:str):
        