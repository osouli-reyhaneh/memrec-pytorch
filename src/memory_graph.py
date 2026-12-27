import networkx as nx
from collections import defaultdict

class CollaborativeMemoryGraph:
    """
    Implements the Dynamic Collaborative Memory Graph from MemRec (ACL 2026).
    Connects isolated semantic user/item memories into relational community signals.
    """
    def __init__(self):
        self.graph = nx.Graph()
        self.user_histories = defaultdict(list)
        self.item_interactions = defaultdict(list)

    def add_interaction(self, user_id, item_id, rating=1.0, timestamp=None):
        self.user_histories[user_id].append((item_id, rating))
        self.item_interactions[item_id].append(user_id)

        user_node = f"user_{user_id}"
        item_node = f"item_{item_id}"

        self.graph.add_node(user_node, node_type="user")
        self.graph.add_node(item_node, node_type="item")
        self.graph.add_edge(user_node, item_node, weight=float(rating))

    def get_peer_users(self, user_id, top_k=5):
        user_node = f"user_{user_id}"
        if user_node not in self.graph:
            return []
        
        user_items = set(self.graph.neighbors(user_node))
        peer_scores = defaultdict(int)
        for item in user_items:
            for neighbor_user in self.graph.neighbors(item):
                if neighbor_user != user_node:
                    peer_scores[neighbor_user] += 1
        
        sorted_peers = sorted(peer_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [int(p[0].split('_')[1]) for p in sorted_peers]

    def get_collaborative_context(self, user_id, max_peers=3, max_peer_items=3):
        peers = self.get_peer_users(user_id, top_k=max_peers)
        peer_item_pool = set()
        for peer in peers:
            items = [item for item, _ in self.user_histories[peer][-max_peer_items:]]
            peer_item_pool.update(items)
        return list(peer_item_pool)
