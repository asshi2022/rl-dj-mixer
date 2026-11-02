"""Sources cited in the reports: key -> bibliographic record."""
SEEN = "(дата звернення: 16.12.2026)"

STAGE1 = {
 "ifpi": f"IFPI. Global Music Report 2026: global recorded music revenues grow 6.4% as record companies drive innovation. URL: https://www.ifpi.org/global-music-report-2026-global-recorded-music-revenues-grow-6-4-as-record-companies-drive-innovation/ {SEEN}.",
 "apple": f"Apple. iPhone User Guide: AutoMix. URL: https://support.apple.com/guide/iphone/aside/iphcba31c44b/ios {SEEN}.",
 "macrumors": f"AutoMix in iOS 26 Adds DJ-Like Song Transitions to Apple Music. MacRumors, 2025. URL: https://www.macrumors.com/2025/06/12/ios-26-automix-apple-music/ {SEEN}.",
 "spotify": f"Spotify. Mix Your Favorite Playlists Seamlessly by Adding Your Own Transitions. Newsroom, 19.08.2025. URL: https://newsroom.spotify.com/2025-08-19/mix-your-favorite-playlists-seamlessly-by-adding-your-own-transitions/ {SEEN}.",
 "djay": f"Algoriddim. djay Pro User Manual: Automix settings. URL: https://help.algoriddim.com/user-manual/djay-pro-mac/settings/automix {SEEN}.",
 "djay20": f"Algoriddim Reinvents DJing with World’s First Real-Time Vocal and Instrumental Separation on new djay Pro AI. 2020. URL: https://algoriddim.com/news/363-algoriddim-reinvents-djing-with-world-s-first-real-time-vocal-and-instrumental-separation-on-new-djay-pro-ai {SEEN}.",
 "kim": "Kim T., Choi M., Sacks E., Yang Y.-H., Nam J. A Computational Analysis of Real-World DJ Mixes using Mix-To-Track Subsequence Alignment. Proc. of the 21st Int. Society for Music Information Retrieval Conf. (ISMIR), 2020, pp. 764–770. arXiv:2008.10267.",
 "veire": "Vande Veire L., De Bie T. From raw audio to a seamless mix: creating an automated DJ system for Drum and Bass. EURASIP Journal on Audio, Speech, and Music Processing, 2018, no. 13, pp. 1–21. DOI: 10.1186/s13636-018-0134-8.",
 "bittner": "Bittner R. M., Gu M., Hernandez G., Humphrey E. J., Jehan T., McCurry H., Montecchio N. Automatic Playlist Sequencing and Transitions. Proc. of the 18th ISMIR Conf., 2017, pp. 442–448.",
 "davies": "Davies M. E. P., Hamel P., Yoshii K., Goto M. AutoMashUpper: Automatic Creation of Multi-Song Music Mashups. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 2014, vol. 22, no. 12, pp. 1726–1737. DOI: 10.1109/TASLP.2014.2347135.",
 "zehren": "Zehren M., Alunno M., Bientinesi P. Automatic Detection of Cue Points for the Emulation of DJ Mixing. Computer Music Journal, 2022, vol. 46, no. 3, pp. 67–82.",
 "sowula": "Sowula R., Knees P. Mosaikbox: Improving Fully Automatic DJ Mixing Through Rule-Based Stem Modification and Precise Beat-Grid Estimation. Proc. of the 25th ISMIR Conf., 2024, pp. 850–857. DOI: 10.5281/zenodo.14877463.",
 "chen": "Chen B.-Y., Hsu W.-H., Liao W.-H., Martínez Ramírez M. A., Mitsufuji Y., Yang Y.-H. Automatic DJ Transitions with Differentiable Audio Effects and Generative Adversarial Networks. Proc. of IEEE ICASSP, 2022. arXiv:2110.06525.",
 "hsu": "Hsu W.-H., Lin L.-J., Lai P.-H., Huang P.-H., Liu J.-Y., Su L., Yang Y.-H. DJustify: Reason-and-Verify DJ Planning for Pop Transitions and Story-Driven Sets. Preprint, 2026. arXiv:2610.33434.",
 "liebman": "Liebman E., Saar-Tsechansky M., Stone P. DJ-MC: A Reinforcement-Learning Agent for Music Playlist Recommendation. Proc. of the 14th Int. Conf. on Autonomous Agents and Multiagent Systems (AAMAS), 2015. arXiv:1401.1880.",
 "kronvall": f"Kronvall V. Mixing Music Using Deep Reinforcement Learning: Master’s thesis. Stockholm: KTH Royal Institute of Technology, 2019. URL: https://www.diva-portal.org/smash/get/diva2:1383502/FULLTEXT01.pdf {SEEN}.",
 "tomasi": "Tomasi F., Cauteruccio J., Kanoria S., Ciosek K., Rinaldi M., Dai Z. Automatic Music Playlist Generation via Simulation-based Reinforcement Learning. Proc. of ACM KDD, 2023. DOI: 10.1145/3580305.3599777.",
 "rouard": "Rouard S., Massa F., Défossez A. Hybrid Transformers for Music Source Separation. 2022. arXiv:2211.08553.",
 "foscarin": "Foscarin F., Schlüter J., Widmer G. Beat This! Accurate Beat Tracking Without DBN Postprocessing. Proc. of the 25th ISMIR Conf., 2024. arXiv:2407.21658.",
 "krum": "Krumhansl C. L. Cognitive Foundations of Musical Pitch. New York: Oxford University Press, 1990.",
 "silero": f"Silero VAD: pre-trained Voice Activity Detector. URL: https://github.com/snakers4/silero-vad {SEEN}.",
 "rubber": f"Breakfast Quay. Rubber Band Library: technical notes. URL: https://breakfastquay.com/rubberband/technical.html {SEEN}.",
 "bs1770": "Recommendation ITU-R BS.1770-5. Algorithms to measure audio programme loudness and true-peak audio level. Geneva: ITU, 2023.",
 "sutton": "Sutton R. S., Barto A. G. Reinforcement Learning: An Introduction. 2nd ed. Cambridge, MA: MIT Press, 2018, 552 p.",
 "ppo": "Schulman J., Wolski F., Dhariwal P., Radford A., Klimov O. Proximal Policy Optimization Algorithms. 2017. arXiv:1707.06347.",
 "awr": "Peng X. B., Kumar A., Zhang G., Levine S. Advantage-Weighted Regression: Simple and Scalable Off-Policy Reinforcement Learning. 2019. arXiv:1910.00177.",
 "fma": "Defferrard M., Benzi K., Vandergheynst P., Bresson X. FMA: A Dataset for Music Analysis. Proc. of the 18th ISMIR Conf., 2017. arXiv:1612.01840.",
 "jamendo": "Bogdanov D., Won M., Tovstogan P., Porter A., Serra X. The MTG-Jamendo Dataset for Automatic Music Tagging. ICML Machine Learning for Music Discovery Workshop, 2019.",
 "musdb": "Rafii Z., Liutkus A., Stöter F.-R., Mimilakis S. I., Bittner R. The MUSDB18 corpus for music separation. 2017. DOI: 10.5281/zenodo.1117372.",
 "giant": "Knees P. et al. Two Data Sets for Tempo Estimation and Key Detection in Electronic Dance Music Annotated from User Corrections. Proc. of the 16th ISMIR Conf., 2015.",
 "unmix": "Schwarz D., Fourer D. UnmixDB: A Dataset for DJ-Mix Information Retrieval. ISMIR Late-Breaking, 2018. DOI: 10.5281/zenodo.1422385.",
 "deam": "Aljanaki A., Yang Y.-H., Soleymani M. Developing a benchmark for emotional analysis of music. PLoS ONE, 2017, vol. 12, no. 3, e0173392. DOI: 10.1371/journal.pone.0173392.",
 "law": "Про авторське право і суміжні права: Закон України від 01.12.2022 № 2811-IX.",
}

STAGE2 = {
 "flexer": "Flexer A. A Closer Look on Artist Filters for Musical Genre Classification. Proc. of the 8th ISMIR Conf., 2007, pp. 341–344.",
 "fawcett": "Fawcett T. An introduction to ROC analysis. Pattern Recognition Letters, 2006, vol. 27, no. 8, pp. 861–874. DOI: 10.1016/j.patrec.2005.10.010.",
 "breiman": "Breiman L. Random Forests. Machine Learning, 2001, vol. 45, pp. 5–32. DOI: 10.1023/A:1010933404324.",
 "friedman": "Friedman J. H. Greedy function approximation: a gradient boosting machine. The Annals of Statistics, 2001, vol. 29, no. 5, pp. 1189–1232. DOI: 10.1214/aos/1013203451.",
 "sklearn": "Pedregosa F. et al. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 2011, vol. 12, pp. 2825–2830.",
 "torch": "Paszke A. et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. Advances in Neural Information Processing Systems 32 (NeurIPS), 2019. arXiv:1912.01703.",
 "kool": "Kool W., van Hoof H., Welling M. Buy 4 REINFORCE Samples, Get a Baseline for Free! ICLR 2019 Workshop: Deep Reinforcement Learning Meets Structured Prediction, 2019.",
 "efron": "Efron B., Tibshirani R. J. An Introduction to the Bootstrap. New York: Chapman & Hall, 1993, 436 p.",
}

STAGE3 = {
 "fastapi": f"FastAPI: documentation. URL: https://fastapi.tiangolo.com/ {SEEN}.",
 "ytdlp": f"yt-dlp: a feature-rich command-line audio/video downloader. URL: https://github.com/yt-dlp/yt-dlp {SEEN}.",
 "yttos": f"YouTube: Terms of Service. URL: https://www.youtube.com/static?gl=UA&template=terms {SEEN}.",
}
