# Analyse d'erreurs du classifieur d'intentions

## test indépendant (2 048, Gemini)

609 erreurs, dont 150 (25%) entre deux intentions de la même catégorie. Les paires les plus fréquentes relient surtout des intentions VOISINES par le sens, parfois rangées dans des catégories différentes (visa / documents de voyage, restaurant / cuisine locale, itinéraire / activités) : ces frontières sont floues même pour un humain.

| Vraie intention | Prédite | Nombre | Exemples |
|---|---|---|---|
| visa_requirements | travel_documents | 18 | هل نحتاج إلى تأiza الدخول لزيارة برلين، وما هي الوثائق المطلوبة؟ · ما هي إجراءات الحصول على تأشيرة فرنسا لشخصين خلال الشهر القادم؟ · ما هي الأوراق اللازمة لملف تأشيرة باريس؟ |
| restaurant_search | local_food | 17 | وين نلقى مطserاكل بحرية في مالte؟ · فين ناكل كويس في تطاوين الليلة؟ · وين ناكل أكل شعبي في وسط مدينة الجزائر |
| local_food | out_of_scope | 11 | أريد ان أعرف ما هي الأكلة الشعبية الأساسية في الوطن القبلي · حدثني عن طقوس تحضير اللبلابي في العاصمة · any hidden spots for tasting horns of gazelle pastry |
| itinerary | tourist_activities | 9 | نحب ننظم سياحة في ليون، اعد لي جدولا للأنشطة لمدة 4 أيام. · What should I do during a weekend in Marseille? · family of 5 heading to Le Caire this winter, map out our daily activit |
| booking_conditions | travel_documents | 8 | أريد معرفة الوثائق المطلوبة والأوراق الرسمية لإنهاء حجز رحلة إلى بانكو · شنوا الأوراق والشهائد اللازمة باش نكمل إجراءات السفر لماليزيا وحدي؟ · Quelles sont les pièces à fournir sur le dossier pour un séjour de 5 j |
| car_rental_search | out_of_scope | 8 | cherche agence loc auto aeroport nice · je cherche à louer un utilitaire pour déménager a Sidi Bou Saïd · je veux un tacot pour rouler un peu |
| destination_recommendation | destination_info | 8 | ما هي أفضل المدن في إيطاليا لعشاق التاريخ والثقافة؟ · Looking for advice: is Japan good for a 10 day getaway in spring? · Dis-moi, Mahdia ou Hammamet c'est mieux pour un séjour détente en juin |
| weather_forecast | weather_current | 8 | Any idea about climate conditions in Cappadoce for tomorrow? · Je veux connaitre la meteo pour nos 5 jours a Dubai. · Fait-il beau les prochains jours ? |
| currency_conversion | exchange_rate | 7 | أحتاج لحساب صريف 2000 ريال سعودي إلى الأورو حالاً. · بدي أعرف كم يطلعوا 90 دينار تونسي بالدولار الأمريكي. · عندي مبلغ 150 يورو عايز اعرف قداش يعادل بالدينار. |
| hotel_search | local_food | 7 | شكون يعاوني نلقى وين بايت في روما جمعة كاملة · زعمة نلقى وين نقعد في بلاصة هادئة للعطلة · chkoun ya3ref nzal mrigel fi Djerba l weekend hadha |

Exactitude par langue : ar 76%, en 84%, fr 80%, tn_ar 60%, tn_lat 52%

Exactitude par catégorie : booking 57%, destination 62%, accommodation 64%, travel_planning 64%, documents 68%, transport 69%, food 72%, activities 72%, car_rental 73%, packages 76%, weather 77%, conversation 81%, out_of_scope 88%, currency 89%

## challenge écrit à la main (180)

28 erreurs, dont 6 (21%) entre deux intentions de la même catégorie. Les paires les plus fréquentes relient surtout des intentions VOISINES par le sens, parfois rangées dans des catégories différentes (visa / documents de voyage, restaurant / cuisine locale, itinéraire / activités) : ces frontières sont floues même pour un humain.

| Vraie intention | Prédite | Nombre | Exemples |
|---|---|---|---|
| guided_circuit | tourist_activities | 3 | أبحث عن جولة سياحية في الجنوب التونسي · فما سيركوي في الصحراء من دوز؟ · Fama excursion l Chenini w Ksar Ouled Soltane? |
| restaurant_search | local_food | 2 | Un bon couscous au poisson à Kélibia, tu connais ? · وين ناكل كسكسي بالحوت باهي في المهدية؟ |
| package_tour | destination_recommendation | 2 | عندكم رحلة منظمة لتركيا في الصيف؟ · Je veux voyager en Turquie en août avec un budget de 1 500 € |
| car_rental_search | out_of_scope | 1 | Je cherche une agence pour louer une voiture à l'aéroport de Monastir. |
| flight_price | flight_search | 1 | Any cheap flights from London to Tunis in May? |
| hotel_amenities | hotel_price | 1 | هل يوجد مسبح في فندق المنستير؟ |
| tourist_activities | out_of_scope | 1 | وين نخرج نتفسح في الليل في سوسة؟ |
| flight_search | flight_price | 1 | Famma vol men Tunis l Paris nhar sebt? |
| weather_forecast | car_rental_price | 1 | Bech tsob ghodwa fi Bizerte? |
| destination_recommendation | out_of_scope | 1 | Win nemchi fi sif m3a l3ayla? |

Exactitude par langue : ar 90%, en 94%, fr 88%, tn_ar 74%, tn_lat 73%

Exactitude par catégorie : packages 46%, food 60%, booking 78%, car_rental 80%, activities 83%, transport 84%, weather 86%, destination 88%, accommodation 89%, out_of_scope 92%, conversation 95%, currency 100%, documents 100%, travel_planning 100%
