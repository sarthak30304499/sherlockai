# # urls.py

# from django.urls import path
# from . import views

# urlpatterns = [
#     path('', views.submit_report, name='submit_report'),
# ]

from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),  # Dedicated home page
    path('fir/', views.index, name='fir_index'),  # FIR Index page
    path('generate_report/', views.generate_report, name='generate_report'),  # Report generation
    path('forensic/', views.forensic_index, name='forensic_index'),
    path('generate_forensic_report/', views.generate_forensic_report, name='generate_forensic_report'),
]
