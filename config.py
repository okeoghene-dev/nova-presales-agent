"""Illustrative product catalog and local routing roster."""
import os

ANALYTICS_PRICE = 89
ANALYTICS_MIN_SEATS = 5
ANALYTICS_ENTERPRISE_SEATS = 100

PRODUCTS = {
    "loomstack_workflow": {
        "display_name": "Loomstack Workflow Engine",
        "description": "Loomstack Workflow Engine connects your CRM, support desk and internal tools so you can automate routine tasks without writing code.",
        "opening_question": "Which part of your workflow would you like to simplify?",
        "knowledge_base": {
            "pricing": "Starter costs $49 per user per month for up to 5 workflows. Growth costs $129 per user per month and includes unlimited workflows and single sign-on. Enterprise has custom pricing and an on-premises option. Growth and Enterprise start at 10 seats.",
            "integrations": "Native integrations: Salesforce, HubSpot, Zendesk, Slack, Google Workspace. Enterprise supports custom API connectors.",
            "deployment": "Standard is multi-tenant cloud (AWS). Enterprise customers can get single-tenant cloud or on-premise for data residency. SOC 2 Type II certified.",
            "onboarding": "Starter/Growth self-serve onboard in under a day. Enterprise onboarding takes 2-4 weeks with a dedicated implementation specialist.",
            "limits": "Workflows max 50 steps. API rate limit 1000 req/min on Growth. No real-time streaming support — event- and schedule-triggered only.",
        },
    },
    "loomstack_analytics": {
        "display_name": "Loomstack Analytics",
        "description": "Loomstack Analytics brings sales and operations data into dashboards so you can spot trends and see how your team is performing.",
        "opening_question": "What would you like to learn from your data?",
        "knowledge_base": {
            "pricing": (f"Analytics costs ${ANALYTICS_PRICE} per user per month with a minimum of "
                        f"{ANALYTICS_MIN_SEATS} seats. Teams with {ANALYTICS_ENTERPRISE_SEATS} or more "
                        "seats can also choose Enterprise with a custom service agreement."),
            "integrations": "Connects to the same data sources as Workflow Engine, plus Snowflake and BigQuery.",
            "deployment": "Cloud-only currently. No on-premise option listed.",
            "onboarding": "Self-serve, typically live within a few hours.",
            "limits": "Dashboards refresh on a 15-minute minimum interval. No real-time streaming dashboards yet.",
        },
    },
}

# "both" is a selection of two catalog entries, not a third product or bundle.
BOTH = "both"
SCOPES = {key: (key,) for key in PRODUCTS}
SCOPES[BOTH] = ("loomstack_workflow", "loomstack_analytics")


def product_names(scope):
    return " and ".join(PRODUCTS[key]["display_name"] for key in SCOPES[scope])


PRESALES_ENGINEERS = [
    {
        "name": "Workflow Specialist",
        "products": ["loomstack_workflow"],
        "available": True,
    },
    {
        "name": "Multi-product Specialist",
        "products": ["loomstack_workflow", "loomstack_analytics"],
        "available": True,
    },
    {
        "name": "Analytics Specialist",
        "products": ["loomstack_analytics"],
        "available": False,
    },
]

CALENDLY_LINK = os.getenv("NOVA_BOOKING_URL", "").strip()

