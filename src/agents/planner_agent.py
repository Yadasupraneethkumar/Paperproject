class PlannerAgent:

    def plan(self, user_query: str):

        """
        Decide what needs to be done.
        """

        plan = {
            "query": user_query,
            "num_papers": 10
        }

        return plan